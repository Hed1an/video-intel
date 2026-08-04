"""核心流水线: 下载 → 转录 → [抽帧+视觉标注] → 关键词/分镜表/爆款原因。

两档模式:
- 粗处理 (默认): 语音转文字 + 关键词。快, 全样本跑。
- 细处理 (--vision): 粗处理 + 抽帧 + 视觉标注 + 分镜表 + 爆款原因。
  只对粗处理里最好的 TOP 视频用。

音频是中间产物, 转录完即删 —— 爆款拆解只留 BGM 名字, 不存音频文件。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .utils import (
    describe_frame,
    extract_audio,
    extract_frames,
    extract_keywords_llm,
    format_timestamp,
    llm_text,
    merge_segments,
    video_duration,
)


# ---------------------------------------------------------------------------
# 1. 下载
# ---------------------------------------------------------------------------

def download_video(url: str, out_dir: Path) -> tuple[Path, dict]:
    """用 yt-dlp 下载视频到 out_dir。

    返回 (视频文件路径, info 字典) —— info 里含 title/description/tags,
    用于提取 BGM 名字 (爆款拆解只留 BGM 名, 不存音频文件)。
    """
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "outtmpl": str(out_dir / "%(title).50s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        # 抖音/小红书等需要 cookies 的场景, 用户可用 --cookies 传入
        "format": "bv*[height<=720]+ba/b[height<=720]/best",
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("requested_downloads"):
            for d in info["requested_downloads"]:
                fp = d.get("filepath")
                if fp and Path(fp).exists():
                    return Path(fp), info
        candidates = sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if candidates:
            return candidates[-1], info
        raise RuntimeError(f"下载完成但找不到文件: {url}")


def extract_bgm_name(info: dict) -> str:
    """从 yt-dlp info 提取 BGM 名字 (title/description 常见 'BGM: xxx')。

    只搜 title + description, 不搜 tags —— tags 常是主题词不是配乐名。
    拿不到就返回空串 —— BGM 名缺失不影响流水线, 人工看视频时补一下即可。
    """
    import re

    haystack = " ".join([
        str(info.get("title", "")),
        str(info.get("description", "")),
    ])
    for pat in [r"BGM[:：]\s*([^\n，,。]{1,40})",
                r"音乐[:：]\s*([^\n，,。]{1,40})",
                r"原声[:：]\s*([^\n，,。]{1,40})"]:
        m = re.search(pat, haystack)
        if m:
            return m.group(1).strip()
    return ""


# ---------------------------------------------------------------------------
# 2. 转录
# ---------------------------------------------------------------------------

def transcribe(audio_path: Path, model_size: str = "small", language: str | None = None) -> dict:
    """faster-whisper 转录。返回 {segments, full_text}。

    language=None 时自动检测 (中英混排/纯英文视频都能处理)。
    vad_filter 默认关闭: Silero VAD 会把带 BGM 的视频 (抖音爆款常态) 整段误删。
    """
    from faster_whisper import WhisperModel

    print(f"[转录] 加载模型 {model_size} ...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    kwargs: dict = {"vad_filter": False}
    if language:
        kwargs["language"] = language
    segments, _info = model.transcribe(str(audio_path), **kwargs)
    segs = merge_segments(segments)
    full_text = "".join(s["text"] for s in segs)
    return {"segments": segs, "full_text": full_text}


# ---------------------------------------------------------------------------
# 3. 抽帧 + 视觉标注 (细处理)
# ---------------------------------------------------------------------------

def annotate_frames(
    frames: list[tuple[Path, float]], backend: str = "codex"
) -> list[dict]:
    """批量视觉标注。frames 为 [(帧文件, 时间秒), ...]。

    backend: codex (推荐) | ollama (本地兜底) | kimi (预留)。
    返回 [{frame, time, 景别, 视角, 画面, 运镜}] —— time 用真实时间戳 (MM:SS)。
    """
    from .utils import describe_frames_batch

    return describe_frames_batch(frames, backend=backend)


def build_storyboard(segments: list[dict], frames_meta: list[dict], duration: float) -> list[dict]:
    """把转录段和帧标注按时间轴合并成逐镜头的分镜表。"""
    rows = []
    for fm in frames_meta:
        t = fm["time"]
        mm, ss = t.split(":")
        t_sec = int(mm) * 60 + int(ss)
        speech = [
            s["text"] for s in segments
            if abs(s["start"] - t_sec) < 2.0 or (s["start"] <= t_sec <= s["end"])
        ]
        rows.append({
            "镜头": len(rows) + 1,
            "时间": t,
            "景别": fm["景别"],
            "视角": fm["视角"],
            "运镜": fm["运镜"],
            "画面": fm["画面"],
            "口播": " / ".join(speech)[:120] if speech else "",
        })
    return rows


def explain_viral_reason(storyboard: list[dict], keywords: list[str], full_text: str) -> str:
    """细处理: 综合分镜表+关键词+口播, 用 LLM (DeepSeek 优先) 分析爆款原因。"""
    if not storyboard:
        return ""
    try:
        sb_preview = "\n".join(
            f"{r['时间']} {r['景别']}/{r['视角']}/{r['运镜']} {r['画面']}"
            for r in storyboard[:10]
        )
        prompt = (
            "你是短视频爆款分析专家。根据下面的分镜表和关键词, 用 3-5 句话分析"
            "这条视频为什么能爆: 钩子怎么抓人的、节奏/镜头语言有什么特点、"
            "戳中了观众什么心理、可复制的套路是什么。\n\n"
            f"关键词: {'、'.join(keywords)}\n\n"
            f"分镜表:\n{sb_preview}\n\n"
            f"口播摘录:\n{full_text[:800]}"
        )
        return llm_text(prompt, timeout=300).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 4. 输出
# ---------------------------------------------------------------------------

def render_markdown(
    title: str,
    url: str,
    duration: float,
    bgm: str,
    keywords: list[str],
    storyboard: list[dict],
    viral_reason: str,
    full_text: str,
    comments: list[str] | None = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- 来源: {url}",
        f"- 时长: {duration:.0f} 秒",
        f"- BGM: {bgm if bgm else '(未标注, 看视频时补)'}",
        "",
        "## 关键词",
        "、".join(keywords) if keywords else "(未提取)",
    ]
    if comments:
        lines += ["", "## 评论区高频词", "、".join(
            _comment_keywords_by_freq(comments, 10)) if comments else "(无)",
            "", "## 评论区摘录", ""]
        lines += [f"- {c[:80]}" for c in comments[:10]]
    if viral_reason:
        lines += ["", "## 爆款原因分析", "", viral_reason]
    if storyboard:
        lines += [
            "",
            "## 分镜表",
            "",
            "| 镜头 | 时间 | 景别 | 视角 | 运镜 | 画面 | 口播 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in storyboard:
            lines.append(
                f"| {r['镜头']} | {r['时间']} | {r['景别']} | {r['视角']} | "
                f"{r['运镜']} | {r['画面']} | {r['口播']} |"
            )
    lines += ["", "## 口播全文", "", full_text[:4000] if full_text else "(无口播/纯BGM视频)"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主流水线 (URL 模式)
# ---------------------------------------------------------------------------

def run_pipeline(
    url: str,
    workdir: Path,
    model_size: str = "small",
    frame_interval: float = 0.0,
    top_keywords: int = 15,
    vision: bool = False,
    vision_backend: str = "codex",
    cookies: str | None = None,
    save_db: bool = False,
) -> dict:
    """跑流水线。vision=False = 粗处理(转录+关键词); vision=True = 细处理(+分镜+爆款原因)。
    save_db=True 时自动入库 (SQLite, 见 db.py)。"""
    t0 = time.time()
    workdir.mkdir(parents=True, exist_ok=True)
    raw_dir = workdir / "raw"

    # 1. 下载
    print(f"[1/5] 下载视频: {url}")
    video, info = download_video(url, raw_dir)
    print(f"      视频: {video.name}")
    duration = video_duration(video)
    bgm = extract_bgm_name(info)

    # 2. 转录 (音频是中间产物, 用完即删)
    print("[2/5] 转录音频 ...")
    audio = workdir / "audio.wav"
    try:
        extract_audio(video, audio)
        trans = transcribe(audio, model_size=model_size)
    finally:
        if audio.exists():
            audio.unlink()  # 只留 BGM 名字, 不存音频文件
            print("      (临时音频已删除)")

    # 3-4. 细处理: 抽帧 + 视觉标注 + 爆款原因
    storyboard: list[dict] = []
    viral_reason = ""
    if vision:
        print("[3/5] 抽帧 (场景检测, 每镜头取中间帧) ...")
        frames = extract_frames(video, workdir / "frames",
                                interval=frame_interval)
        print(f"[4/5] 视觉标注 {len(frames)} 帧 (后端: {vision_backend}) ...")
        frames_meta = annotate_frames(frames, backend=vision_backend)
        storyboard = build_storyboard(trans["segments"], frames_meta, duration)
    else:
        print("[3/5] 粗处理模式: 跳过抽帧/视觉 (细处理用 --vision)")

    # 5. 关键词 + 报告 (口播关键词 + 评论高频词, 交叉验证)
    print("[5/5] 提取关键词 (口播 + 评论区) ...")
    keywords = extract_keywords_llm(trans["full_text"], top=top_keywords) if trans["full_text"].strip() else []
    comments = fetch_comments(url, cookies=cookies)
    comment_keywords = extract_comment_keywords(comments) if comments else []
    if comment_keywords:
        # 评论词是"用户真实语言", 优先展示
        keywords = list(dict.fromkeys(comment_keywords + keywords))[:top_keywords + 10]
    if vision:
        viral_reason = explain_viral_reason(storyboard, keywords, trans["full_text"])
    title = video.stem
    md = render_markdown(title, url, duration, bgm, keywords, storyboard, viral_reason, trans["full_text"], comments)
    report = workdir / f"{title}.md"
    report.write_text(md, encoding="utf-8")

    data = {
        "url": url, "title": title, "duration": duration, "bgm": bgm,
        "keywords": keywords, "storyboard": storyboard,
        "viral_reason": viral_reason, "transcript": trans["full_text"],
        "comments": comments, "comment_keywords": comment_keywords,
    }
    (workdir / f"{title}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n✅ 完成, 用时 {time.time()-t0:.0f}s")
    print(f"   报告: {report}")
    if save_db:
        from .db import save_analysis
        vid = save_analysis(
            {"url": url, "title": title, "duration": duration, "bgm": bgm,
             "keywords": keywords, "storyboard": storyboard,
             "viral_reason": viral_reason, "transcript": trans["full_text"],
             "comments": comments, "comment_keywords": comment_keywords},
            platform=_platform_of(url),
        )
        print(f"   🗄️ 已入库 video_id={vid}")
    return {"report_path": report, "keywords": keywords,
            "storyboard": storyboard, "viral_reason": viral_reason,
            "transcript": trans["full_text"]}


# ---------------------------------------------------------------------------
# 本地文件模式 (跳过下载)
# ---------------------------------------------------------------------------

def _run_local_file(
    video: Path,
    workdir: Path,
    model_size: str = "small",
    frame_interval: float = 0.0,
    top_keywords: int = 15,
    vision: bool = False,
    vision_backend: str = "codex",
) -> dict:
    """输入为本地视频文件时, 从转录开始跑。"""
    import json as _json

    t0 = time.time()
    workdir.mkdir(parents=True, exist_ok=True)

    duration = video_duration(video)
    print(f"[1/4] 本地视频: {video.name} ({duration:.0f}s)")

    print("[2/4] 转录音频 ...")
    audio = workdir / "audio.wav"
    try:
        extract_audio(video, audio)
        trans = transcribe(audio, model_size=model_size)
    finally:
        if audio.exists():
            audio.unlink()
            print("      (临时音频已删除)")

    storyboard: list[dict] = []
    viral_reason = ""
    if vision:
        print("[3/4] 抽帧 (场景检测, 每镜头取中间帧) ...")
        frames = extract_frames(video, workdir / "frames",
                                interval=frame_interval)
        print(f"[4/4] 视觉标注 {len(frames)} 帧 (后端: {vision_backend}) ...")
        frames_meta = annotate_frames(frames, backend=vision_backend)
        storyboard = build_storyboard(trans["segments"], frames_meta, duration)
    else:
        print("[3/4] 粗处理模式: 跳过抽帧/视觉 (细处理用 --vision)")

    keywords = extract_keywords_llm(trans["full_text"], top=top_keywords) if trans["full_text"].strip() else []
    if vision:
        viral_reason = explain_viral_reason(storyboard, keywords, trans["full_text"])
    title = video.stem
    md = render_markdown(title, str(video), duration, "", keywords, storyboard, viral_reason, trans["full_text"])
    report = workdir / f"{title}.md"
    report.write_text(md, encoding="utf-8")
    (workdir / f"{title}.json").write_text(
        _json.dumps({"title": title, "duration": duration, "bgm": "",
                     "keywords": keywords, "storyboard": storyboard,
                     "viral_reason": viral_reason, "transcript": trans["full_text"]},
                    ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n✅ 完成, 用时 {time.time()-t0:.0f}s")
    return {"report_path": report, "keywords": keywords,
            "storyboard": storyboard, "viral_reason": viral_reason,
            "transcript": trans["full_text"]}


# ---------------------------------------------------------------------------
# 5. 检索 + 筛选爆款 (search 子命令)
# ---------------------------------------------------------------------------

PLATFORM_PREFIX = {
    "bilibili": "bilisearch",
    "youtube": "ytsearch",
    # 抖音/小红书无开放搜索 → 半自动: 用户从 App 复制链接到 urls-file
}


def fetch_comments(url: str, max_comments: int = 50, cookies: str | None = None) -> list[str]:
    """抓取视频评论区文本 (yt-dlp getcomments)。平台支持有限: YouTube/B站可, 抖音/小红书通常无。

    返回评论文本列表 (去重)。失败返回空列表 —— 评论是增强信息, 缺了不影响主流程。
    """
    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "getcomments": True,
        "max_comments": max_comments,
        "cookiefile": cookies,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            comments: list[str] = []
            for c in (info.get("comments") or [])[:max_comments]:
                text = (c.get("text") or "").strip()
                if text and text not in comments:
                    comments.append(text)
            return comments
    except Exception as e:
        print(f"  (评论抓取不可用: {type(e).__name__})")
        return []


def extract_comment_keywords(comments: list[str], top: int = 10) -> list[str]:
    """从评论区提取高频关键词。

    优先本地 LLM (理解语义), 失败降级词频统计。评论是"用户真实语言",
    是阶段 3 关键词交叉验证的黄金来源。
    """
    if not comments:
        return []
    try:
        sample = "\n".join(comments[:40])[:2000]
        prompt = (
            "下面是某短视频的评论区(用户真实留言)。提取用户最关心/最常提到的"
            f"{top} 个关键词(问题、需求、槽点、亮点), 用顿号分隔, 不要解释。\n\n评论:\n{sample}"
        )
        raw = llm_text(prompt, timeout=180)
        raw = raw.replace("，", "、").replace(",", "、").strip()
        words = [w.strip() for w in raw.split("、") if w.strip()]
        if len(words) >= 3:
            return words[:top]
    except Exception:
        pass
    # 降级: 词频
    return _comment_keywords_by_freq(comments, top)


def _comment_keywords_by_freq(comments: list[str], top: int) -> list[str]:
    """评论词频兜底: 高频出现的短语。"""
    import re
    from collections import Counter

    freq: Counter = Counter()
    for c in comments:
        words = re.findall(r"[\u4e00-\u9fff]{2,6}|[a-zA-Z]{3,}", c.lower())
        for w in words:
            if w not in {"这个", "那个", "什么", "怎么", "可以", "就是", "还是", "没有", "不是", "真的", "感觉", "知道"}:
                freq[w] += 1
    return [w for w, _ in freq.most_common(top)]


def search_videos(keyword: str, platform: str, limit: int = 10) -> list[dict]:
    """用 yt-dlp 搜索关键词, 返回 [{title, view_count, like_count, duration, url}]。

    支持 bilibili (bilisearch) / youtube (ytsearch)。
    抖音/小红书反爬严格无开放搜索, 走半自动 urls-file 模式 (见 batch_analyze)。
    """
    import yt_dlp

    prefix = PLATFORM_PREFIX.get(platform)
    if not prefix:
        raise ValueError(
            f"平台 {platform} 无开放搜索。抖音/小红书请用半自动模式: "
            "在 App 复制分享链接, 存到 txt 文件后用 --urls-file 批量拆解。"
        )

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,  # 需要真实播放量/点赞, 必须非 flat
        "playlist_items": f"1-{limit}",
        "skip_download": True,
    }
    results: list[dict] = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"{prefix}{limit}:{keyword}", download=False)
        for entry in info.get("entries", []):
            if not entry:
                continue
            url = entry.get("webpage_url") or entry.get("url")
            if not url:
                continue
            results.append({
                "title": entry.get("title", ""),
                "view_count": entry.get("view_count") or 0,
                "like_count": entry.get("like_count") or 0,
                "duration": entry.get("duration") or 0,
                "url": url,
            })
    # 按播放量排序 (播放量为 0 的排后面)
    results.sort(key=lambda r: r["view_count"], reverse=True)
    return results


def search_and_analyze(
    keyword: str,
    platform: str,
    top: int,
    workdir,
    model_size: str = "small",
    frame_interval: float = 0.0,
    top_keywords: int = 15,
    vision: bool = False,
    vision_backend: str = "codex",
    cookies: str | None = None,
    save_db: bool = False,
) -> list[dict]:
    """关键词 → 检索 → 按播放量筛选 TOP → 逐个拆解。"""
    print(f"[检索] 关键词「{keyword}」平台 {platform} ...")
    results = search_videos(keyword, platform, limit=max(top * 3, 10))
    print(f"[筛选] 共 {len(results)} 条候选, 取播放量 TOP {top}")

    analyzed = []
    for i, r in enumerate(results[:top]):
        print(f"\n===== 拆解 {i+1}/{top}: {r['title'][:40]} (播放 {r['view_count']}) =====")
        try:
            out = workdir / f"{i+1:02d}_{_safe_name(r['title'])}"
            res = run_pipeline(r["url"], out, model_size=model_size,
                               frame_interval=frame_interval,
                               top_keywords=top_keywords, vision=vision,
                               vision_backend=vision_backend, cookies=cookies,
                               save_db=save_db)
            res["source"] = r
            analyzed.append(res)
        except Exception as e:
            print(f"  ⚠️ 拆解失败: {e}")
    return analyzed


def _safe_name(title: str) -> str:
    import re
    return re.sub(r'[\\/:*?"<>|]', "_", title)[:30]


def _platform_of(url: str) -> str:
    """从 URL 粗判平台。"""
    u = url.lower()
    if "bilibili" in u or "b23.tv" in u:
        return "bilibili"
    if "youtube" in u or "youtu.be" in u:
        return "youtube"
    if "douyin" in u or "v.douyin" in u:
        return "douyin"
    if "xiaohongshu" in u or "xhslink" in u:
        return "xiaohongshu"
    if u.startswith("local:"):
        return "local"
    return "other"


# ---------------------------------------------------------------------------
# 6. 批量拆解 (半自动 urls-file 模式, 抖音/小红书用)
# ---------------------------------------------------------------------------

def batch_analyze(
    urls_file: Path,
    workdir,
    model_size: str = "small",
    frame_interval: float = 0.0,
    top_keywords: int = 15,
    vision: bool = False,
    vision_backend: str = "codex",
    cookies: str | None = None,
    save_db: bool = False,
) -> list[dict]:
    """从 txt 文件批量读取视频链接逐个拆解。每行一个 URL (可带 # 注释)。

    抖音/小红书半自动工作流:
      1. 在 App 里搜关键词 → 看播放量挑爆款 → 点分享复制链接
      2. 粘贴到 urls.txt (每行一个)
      3. video-intel analyze --urls-file urls.txt --cookies cookies.txt
    """
    lines = [l.strip() for l in urls_file.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith("#")]
    if not lines:
        raise ValueError(f"urls 文件为空: {urls_file}")

    print(f"[批量] 共 {len(lines)} 条链接")
    analyzed = []
    for i, url in enumerate(lines):
        print(f"\n===== 拆解 {i+1}/{len(lines)}: {url[:60]} =====")
        try:
            out = workdir / f"{i+1:02d}_{_safe_name(url.split('/')[-1][:20])}"
            res = run_pipeline(url, out, model_size=model_size,
                               frame_interval=frame_interval,
                               top_keywords=top_keywords, vision=vision,
                               vision_backend=vision_backend, cookies=cookies,
                               save_db=save_db)
            analyzed.append(res)
        except Exception as e:
            print(f"  ⚠️ 拆解失败: {e}")
    return analyzed
