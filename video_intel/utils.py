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


def extract_frames(
    video_path: Path, out_dir: Path, interval: float = 0.0, max_frames: int = 20
) -> list[tuple[Path, float]]:
    """抽关键帧。返回 [(帧文件, 时间秒), ...] 按时间排序。

    - interval > 0: 固定间隔抽帧 (ffmpeg fps 采样)
    - interval = 0 (默认): 场景检测抽帧 (PySceneDetect), 每个镜头取 1 帧中间帧
      —— 比固定间隔更准: 短镜头不漏、长镜头不重复, 且帧数天然受镜头数约束。

    max_frames 上限防止长视频抽太多帧 —— 本地视觉模型每帧推理数十秒,
    20 帧已足够看出镜头语言, 再多就是浪费 (钱和时间都是成本)。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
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
        # 帧数上限
        if len(frames) > max_frames:
            keep = frames[:: len(frames) // max_frames + 1][:max_frames]
            frames = keep
        return [(f, i * interval) for i, f in enumerate(frames)]

    # 场景检测抽帧
    import cv2
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=27.0))
    sm.detect_scenes(video=video)
    scene_list = sm.get_scene_list()
    if not scene_list:
        # 无场景切换 (单镜头视频) → 退回固定间隔
        return extract_frames(video_path, out_dir, interval=3.0, max_frames=max_frames)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    result: list[tuple[Path, float]] = []
    try:
        for i, scene in enumerate(scene_list[:max_frames]):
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
    return result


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
# Ollama (本地视觉/文本模型)
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "qwen3-vl:4b"  # 可被 --vision-model 覆盖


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
    """单帧视觉标注: 景别/视角/画面内容/运镜。返回结构化 dict。"""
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


def extract_keywords_llm(text: str, top: int = 15) -> list[str]:
    """提取关键词。优先本地 LLM (中文场景比纯词频准), 失败时降级词频统计。"""
    if not text.strip():
        return []
    try:
        prompt = (
            "从下面的短视频口播文案中提取最核心的关键词(用户会搜索的词、主题词、"
            f"产品词、痛点词), 只输出 {top} 个词, 用顿号分隔, 不要解释。\n\n文案:\n{text[:3000]}"
        )
        raw = ollama_generate(prompt, model="qwen3-vl:4b", timeout=180)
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
