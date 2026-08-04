"""CLI 入口: video-intel <url> [选项]"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="video-intel",
        description="从短视频拆解关键词/镜头语言 (全本地运行)。\n"
                    "默认粗处理 (转录+关键词, 快); --vision 细处理 (加分镜表+爆款原因)。",
    )
    parser.add_argument("url", help="视频链接 (抖音/小红书/B站/YouTube 等) 或本地视频文件路径")
    parser.add_argument("-o", "--output", default="./out", help="输出目录 (默认 ./out)")
    parser.add_argument("--model", default="small",
                        help="Whisper 模型: tiny/base/small/medium/large-v3 (默认 small)")
    parser.add_argument("--frame-interval", type=float, default=0.0,
                        help="细处理抽帧间隔秒数 (默认 0=自适应, 保证总帧数≤20)")
    parser.add_argument("--top-keywords", type=int, default=15,
                        help="关键词数量 (默认 15)")
    parser.add_argument("--vision", action="store_true",
                        help="细处理: 抽帧+视觉标注+分镜表+爆款原因 (慢, 只对 TOP 视频用)")
    parser.add_argument("--cookies", help="yt-dlp cookies 文件 (抖音/小红书可能需要)")
    parser.add_argument("--vision-model", default="qwen3-vl:4b",
                        help="Ollama 视觉模型 (默认 qwen3-vl:4b)")
    parser.add_argument("--version", action="version", version=f"video-intel {__version__}")
    args = parser.parse_args()

    from .utils import VISION_MODEL
    if args.vision_model != VISION_MODEL:
        import video_intel.utils as utils
        utils.VISION_MODEL = args.vision_model

    url = args.url
    if Path(url).exists():
        from .pipeline import _run_local_file
        result = _run_local_file(Path(url), Path(args.output),
                                 model_size=args.model,
                                 frame_interval=args.frame_interval,
                                 top_keywords=args.top_keywords,
                                 vision=args.vision)
        print(f"报告: {result['report_path']}")
        return

    result = run_pipeline(
        url=url,
        workdir=Path(args.output),
        model_size=args.model,
        frame_interval=args.frame_interval,
        top_keywords=args.top_keywords,
        vision=args.vision,
        cookies=args.cookies,
    )
    print(f"报告: {result['report_path']}")


if __name__ == "__main__":
    main()
