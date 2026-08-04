"""工具函数: ffmpeg 调用、Ollama 调用、文件工具。"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------

FFMPEG = "ffmpeg"


def extract_audio(video_path: Path, out_path: Path) -> Path:
    """抽取音频 (16kHz 单声道 wav, Whisper 最佳输入)。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG, "-y", "-i", str(video_path),
            "-vn", "-ac", "1", "-ar", "16000",
            str(out_path),
        ],
        check=True, capture_output=True,
    )
    return out_path


# 场景检测: 镜头数低于此值 = 视频基本静态(口播/录屏), 回退均匀采样
SCENE_MIN_FRAMES = 8
# 帧去重: 16x16 灰度缩略图, 与最后保留帧的平均差 ≤ 此值视为近重复
DEDUP_THUMB = 16
DEDUP_THRESHOLD = 2.0


def auto_frame_budget(duration: float, max_frames: int = 100) -> int:
    """按时长定帧预算 (参考 claude-video): 短视频密集, 长视频稀疏。

    ≤30s → 30 帧 (爆款常态, 最密) | ≤60s → 40 | ≤180s → 60 | ≤600s → 80 | 其余 → 100
    """
    if duration <= 30:
        return min(max_frames, max(12, int(round(duration))))
    if duration <= 60:
        return min(max_frames, 40)
    if duration <= 180:
        return min(max_frames, 60)
    if duration <= 600:
        return min(max_frames, 80)
    return max_frames


def _dedup_frames(frames: list[tuple[Path, float]]) -> list[tuple[Path, float]]:
    """帧去重: 16x16 灰度缩略图 + 平均绝对差, 与最后保留帧比较。

    静态画面/口播镜头不重复标注, 省视觉 token 和时间 (参考 claude-video dedup)。
    """
    import struct
    import subprocess

    if len(frames) <= 1:
        return frames

    def _thumb_avg(fp: Path) -> float:
        # ffmpeg 缩放为 16x16 灰度, 输出 rawvideo; 取平均亮度
        raw = subprocess.run(
            [FFMPEG, "-y", "-i", str(fp), "-vf", "scale=16:16,format=gray",
             "-f", "rawvideo", "pipe:1"],
            check=True, capture_output=True,
        ).stdout
        if not raw:
            return 0.0
        return sum(raw) / len(raw)

    kept: list[tuple[Path, float]] = []
    last_avg: float | None = None
    for fp, t in frames:
        try:
            avg = _thumb_avg(fp)
        except Exception:
            kept.append((fp, t))  # 缩略图失败则保留
            continue
        if last_avg is None or abs(avg - last_avg) > DEDUP_THRESHOLD:
            kept.append((fp, t))
            last_avg = avg
        # 近重复: 丢弃
    return kept


def extract_frames(
    video_path: Path, out_dir: Path, interval: float = 0.0, max_frames: int = 0
) -> list[tuple[Path, float]]:
    """抽关键帧。返回 [(帧文件, 时间秒), ...] 按时间排序。

    - interval > 0: 固定间隔抽帧 (ffmpeg fps 采样)
    - interval = 0 (默认): 场景检测抽帧 (PySceneDetect), 每个镜头取 1 帧中间帧;
      场景太少 (<8 镜头, 口播/录屏类) 自动回退均匀采样;
      随后做帧去重 (静态画面不重复)。

    max_frames: 0=按时长自动预算 (auto_frame_budget); 指定则覆盖。
    """
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    duration = video_duration(video_path)
    budget = max_frames or auto_frame_budget(duration)

    if interval > 0:
        subprocess.run(
            [
                FFMPEG, "-y", "-i", str(video_path),
                "-vf", f"fps=1/{interval},scale=480:-1",
                "-q:v", "3",
                str(out_dir / "frame_%04d.jpg"),
            ],
            check=True, capture_output=True,
        )
        frames = sorted(out_dir.glob("frame_*.jpg"))
        if len(frames) > budget:
            keep = frames[:: len(frames) // budget + 1][:budget]
            frames = keep
        return _dedup_frames([(f, i * interval) for i, f in enumerate(frames)])

    # 场景检测抽帧
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=27.0))
    sm.detect_scenes(video=video)
    scene_list = sm.get_scene_list()

    if len(scene_list) < SCENE_MIN_FRAMES:
        # 口播/录屏等静态视频: 场景检测不可靠 → 均匀采样
        sub_fps = max(0.5, budget / max(duration, 1))
        subprocess.run(
            [
                FFMPEG, "-y", "-i", str(video_path),
                "-vf", f"fps={sub_fps},scale=480:-1",
                "-q:v", "3",
                str(out_dir / "frame_%04d.jpg"),
            ],
            check=True, capture_output=True,
        )
        frames = sorted(out_dir.glob("frame_*.jpg"))[:budget]
        result = []
        for i, fp in enumerate(frames):
            t = i / sub_fps if sub_fps else i * 3.0
            result.append((fp, t))
        return _dedup_frames(result)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    result: list[tuple[Path, float]] = []
    try:
        for i, scene in enumerate(scene_list):
            if len(result) >= budget:
                break
            start = scene[0].get_frames()
            end = scene[1].get_frames()
            mid = (start + end) // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # 缩到宽 480 再存, 省显存和推理时间
            h, w = frame.shape[:2]
            if w > 480:
                frame = cv2.resize(frame, (480, int(h * 480 / w)))
            fp = out_dir / f"scene_{i:04d}.jpg"
            if cv2.imwrite(str(fp), frame):
                result.append((fp, mid / fps))
    finally:
        cap.release()
    return _dedup_frames(result)


def video_duration(video_path: Path) -> float:
    """用 ffprobe 拿视频时长 (秒)。"""
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "json", str(video_path)],
        check=True, capture_output=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def frame_timestamp(frame_idx: int, interval: float) -> str:
    """帧序号 -> 时间戳字符串 (MM:SS)。"""
    t = frame_idx * interval
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


# ---------------------------------------------------------------------------
# LLM 调用: 文本任务与视觉任务分离
#   - 文本任务 (关键词/爆款原因/评论词) → DeepSeek API (质量高, 有 key)
#   - 视觉任务 (分镜表景别/视角/运镜) → 本地 Ollama (0 token, 看画面必须视觉模型)
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "qwen3-vl:4b"  # 可被 --vision-model 覆盖

# DeepSeek (OpenAI 兼容), 用环境变量 DEEPSEEK_API_KEY
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"  # 文本任务默认


def llm_text(prompt: str, model: str | None = None, timeout: int = 300) -> str:
    """文本任务 LLM 调用。默认 DeepSeek API, 失败降级本地 Ollama。

    DeepSeek 质量高于本地 4b 模型, 且文本任务按 token 计费很便宜;
    本地 Ollama 作为无 key/离线时的兜底。
    """
    api_key = _get_env_key("DEEPSEEK_API_KEY")
    if api_key:
        try:
            import urllib.request

            payload = {
                "model": model or DEEPSEEK_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "stream": False,
            }
            req = urllib.request.Request(
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
            content = data["choices"][0]["message"]["content"]
            if content and content.strip():
                return content.strip()
        except Exception:
            print("  (DeepSeek 调用失败, 降级本地 Ollama)")
    return ollama_generate(prompt, timeout=timeout)


def _get_env_key(name: str) -> str | None:
    """从环境变量取 key。DeepSeek 额外支持 codegen.env 的 FALLBACK_DEEPSEEK_API_KEY。

    (Hermes 环境把 key 放在 codegen.env, 工具自动读取, 无需重复配置)
    """
    import os

    val = os.environ.get(name)
    if val:
        return val
    if name == "DEEPSEEK_API_KEY":
        for env_path in [
            Path(os.environ.get("HERMES_HOME", "")) / "codegen.env",
            Path.home() / ".hermes" / "codegen.env",
        ]:
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("FALLBACK_DEEPSEEK_API_KEY="):
                        key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if key and not key.startswith("#"):
                            return key
    return None


def ollama_generate(
    prompt: str,
    model: str = VISION_MODEL,
    images: list[str] | None = None,
    timeout: int = 300,
) -> str:
    """调本地 Ollama。images 为 base64 列表。返回生成文本。"""
    import urllib.request

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if images:
        payload["images"] = images
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data.get("response", "")


def image_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def describe_frame(frame_path: Path) -> dict[str, str]:
    """单帧视觉标注 (本地 Ollama 兜底): 景别/视角/画面内容/运镜。"""
    prompt = (
        "你是短视频镜头分析器。分析这张视频帧, 只输出一行 JSON, 字段:\n"
        '{"景别":"特写|近景|中景|全景|远景", "视角":"第一人称POV|第二人称对镜头|第三人称旁观", '
        '"画面":"一句话描述画面主体和动作", "运镜":"固定|推|拉|摇|移|跟|手持晃动"}'
    )
    raw = ollama_generate(prompt, images=[image_to_b64(frame_path)])
    # 容错解析: 提取 JSON 片段
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else {"画面": raw.strip()[:80]}
    except json.JSONDecodeError:
        return {"画面": raw.strip()[:80]}


# 视觉后端选择: codex (推荐, 质量高) | ollama (本地兜底) | kimi (预留)
VISION_BACKEND = "codex"


def describe_frames_batch(
    frames: list[tuple[Path, float]],
    backend: str = "codex",
    max_per_call: int = 10,
) -> list[dict]:
    """批量视觉标注: 一次调用标注多帧, 比逐帧省大量开销。

    backend:
      - codex: 调 Codex CLI (底层模型带视觉, 质量高) — 一次调用批量标注
      - ollama: 本地 Ollama qwen3-vl (0 token, 兜底)
      - kimi: 预留 (月之暗面视觉 API, 后续配 key 接入)
    """
    if not frames:
        return []
    if backend == "ollama":
        return [_frame_meta(fp, t, describe_frame(fp)) for fp, t in frames]
    if backend == "kimi":
        # TODO: 接入 Kimi 视觉 API (用户后续提供 key/模型名)
        print("  (kimi 后端未配置, 降级 ollama)")
        return [_frame_meta(fp, t, describe_frame(fp)) for fp, t in frames]

    # codex 批量
    all_meta: list[dict] = []
    for i in range(0, len(frames), max_per_call):
        chunk = frames[i:i + max_per_call]
        all_meta.extend(_describe_frames_codex(chunk))
    return all_meta


def _describe_frames_codex(frames: list[tuple[Path, float]]) -> list[dict]:
    """调 Codex CLI 批量看图, 返回 [{frame, time, 景别, 视角, 画面, 运镜}]。"""
    import subprocess

    paths = "、".join(str(fp) for fp, _ in frames)
    prompt = (
        f"看图: {paths}。这是短视频的连续帧。对每张图输出一行JSON数组元素, 格式: "
        '{"frame":"文件名","景别":"特写|近景|中景|全景|远景",'
        '"视角":"第一人称POV|第二人称对镜头|第三人称旁观",'
        '"画面":"一句话描述主体动作","运镜":"固定|推|拉|摇|移|跟"}。'
        "只输出JSON数组, 不要解释。"
    )
    try:
        r = subprocess.run(
            ["codex", "exec", "--skip-git-repo-check", prompt],
            capture_output=True, text=True, encoding="utf-8", timeout=600,
        )
        raw = r.stdout + r.stderr
        items = _extract_json_array(raw)
        if items is None:
            print(f"  (codex 无 JSON 输出, 降级 ollama: {raw[-120:]})")
            return [_frame_meta(fp, t, describe_frame(fp)) for fp, t in frames]
        by_name = {str(fp.name): (fp, t) for fp, t in frames}
        result = []
        for it in items:
            name = str(it.get("frame", ""))
            if name in by_name:
                fp, t = by_name[name]
                result.append(_frame_meta(fp, t, it))
        # 补齐漏掉的帧
        done = {r["frame"] for r in result}
        for fp, t in frames:
            if fp.name not in done:
                result.append(_frame_meta(fp, t, describe_frame(fp)))
        return result
    except Exception as e:
        print(f"  (codex 调用失败: {e}, 降级 ollama)")
        return [_frame_meta(fp, t, describe_frame(fp)) for fp, t in frames]


def _extract_json_array(raw: str) -> list | None:
    """从 codex 输出中提取 JSON 数组。

    codex 输出常包含多份相同 JSON (渲染层+实际输出), 用 json.JSONDecoder.raw_decode
    扫描所有候选块, 返回第一个能解析为数组的。单个元素也兼容 (包成列表)。
    """
    import json as _json

    decoder = _json.JSONDecoder()
    idx = 0
    while idx < len(raw):
        # 找到下一个 [ 或 {
        start = -1
        while idx < len(raw):
            if raw[idx] in "[{":
                start = idx
                break
            idx += 1
        if start < 0:
            return None
        try:
            obj, end = decoder.raw_decode(raw[start:])
            if isinstance(obj, list) and obj:
                return obj
            if isinstance(obj, dict):
                return [obj]
            idx = start + 1  # 跳过失败的候选
        except Exception:
            idx = start + 1
    return None


def _frame_meta(fp: Path, t: float, desc: dict) -> dict:
    return {
        "frame": fp.name,
        "time": format_timestamp(t),
        "景别": desc.get("景别", ""),
        "视角": desc.get("视角", ""),
        "画面": desc.get("画面", ""),
        "运镜": desc.get("运镜", ""),
    }


def extract_keywords_llm(text: str, top: int = 15) -> list[str]:
    """提取关键词。优先 DeepSeek (质量高), 失败降级本地 LLM, 再降级词频。"""
    if not text.strip():
        return []
    try:
        prompt = (
            "从下面的短视频口播文案中提取最核心的关键词(用户会搜索的词、主题词、"
            f"产品词、痛点词), 只输出 {top} 个词, 用顿号分隔, 不要解释。\n\n文案:\n{text[:3000]}"
        )
        raw = llm_text(prompt, timeout=180)
        raw = raw.replace("，", "、").replace(",", "、").strip()
        words = [w.strip() for w in raw.split("、") if w.strip()]
        if len(words) >= 3:
            return words[:top]
    except Exception:
        pass
    # 降级: 词频统计兜底
    return _keywords_by_freq(text, top)


def _keywords_by_freq(text: str, top: int) -> list[str]:
    """无 LLM 时的词频兜底: 按出现次数排中文词/英文词。"""
    import re
    from collections import Counter

    words = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{3,}", text.lower())
    if not words:
        return []
    # 简单停用词
    stop = {"我们", "你们", "他们", "这个", "那个", "一个", "什么", "怎么",
            "可以", "就是", "还是", "没有", "不是", "这样", "然后", "因为",
            "the", "and", "you", "that", "this", "with", "your", "for"}
    freq = Counter(w for w in words if w not in stop)
    return [w for w, _ in freq.most_common(top)]


# ---------------------------------------------------------------------------
# 文本工具
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


def merge_segments(segments) -> list[dict]:
    """faster-whisper segments -> [{start,end,text}]"""
    return [
        {"start": seg.start, "end": seg.end, "text": seg.text.strip()}
        for seg in segments
        if seg.text.strip()
    ]
