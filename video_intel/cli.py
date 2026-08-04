"""CLI 入口: video-intel <命令> [选项]

命令:
  analyze   (默认) 拆解单条视频: 粗处理(转录+关键词) 或 --vision 细处理(分镜表+爆款原因)
  search    关键词检索 → 筛选爆款 → 逐个拆解 (B站/YouTube 全自动)
  批量模式   --urls-file urls.txt 半自动批量 (抖音/小红书等: 手动复制分享链接)

示例:
  video-intel analyze "https://www.bilibili.com/video/BVxxx" -o out/xx
  video-intel analyze "本地视频.mp4" --vision -o out/xx
  video-intel search "宠物洗澡" --platform bilibili --top 5 -o out/xx
  video-intel analyze --urls-file links.txt -o out/batch
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .pipeline import run_pipeline


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", default="./out", help="输出目录 (默认 ./out)")
    parser.add_argument("--model", default="small",
                        help="Whisper 模型: tiny/base/small/medium/large-v3 (默认 small)")
    parser.add_argument("--frame-interval", type=float, default=0.0,
                        help="细处理抽帧间隔秒数 (默认 0=场景检测)")
    parser.add_argument("--top-keywords", type=int, default=15,
                        help="关键词数量 (默认 15)")
    parser.add_argument("--vision", action="store_true",
                        help="细处理: 抽帧+视觉标注+分镜表+爆款原因 (慢, 只对 TOP 视频用)")
    parser.add_argument("--vision-backend", default="codex",
                        choices=["codex", "ollama", "kimi"],
                        help="视觉标注后端: codex(默认,质量高) | ollama(本地0token) | kimi(预留)")
    parser.add_argument("--cookies", help="yt-dlp cookies 文件 (抖音/小红书可能需要)")
    parser.add_argument("--vision-model", default="qwen3-vl:4b",
                        help="Ollama 视觉模型 (默认 qwen3-vl:4b)")
    parser.add_argument("--db", action="store_true",
                        help="分析结果入库 (SQLite data/video-intel.db)")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="video-intel",
        description="从短视频拆解关键词/镜头语言 (全本地运行)。"
                    "粗处理=转录+关键词; --vision 细处理=加分镜表+爆款原因; "
                    "search=关键词检索爆款; --urls-file=批量拆解。",
    )
    parser.add_argument("--version", action="version", version=f"video-intel {__version__}")
    sub = parser.add_subparsers(dest="command")

    # analyze 子命令
    p_analyze = sub.add_parser("analyze", help="拆解单条视频 (URL 或本地文件)")
    p_analyze.add_argument("target", nargs="?", help="视频 URL 或本地文件路径")
    p_analyze.add_argument("--urls-file", help="批量模式: txt 文件每行一个链接 (抖音/小红书半自动)")
    _add_common(p_analyze)

    # search 子命令
    p_search = sub.add_parser("search", help="关键词检索 → 筛选爆款 → 逐个拆解")
    p_search.add_argument("keyword", help="搜索关键词")
    p_search.add_argument("--platform", default="bilibili",
                          choices=["bilibili", "youtube", "douyin", "xiaohongshu"],
                          help="搜索平台 (默认 bilibili; 抖音/小红书仅半自动, 见说明)")
    p_search.add_argument("--top", type=int, default=5,
                          help="筛选并拆解前 N 个爆款 (默认 5)")
    _add_common(p_search)

    # db 子命令
    p_db = sub.add_parser("db", help="数据库: 查看统计/关键词排行/爆款排行")
    p_db.add_argument("action", nargs="?", default="stats",
                      choices=["stats", "keywords", "videos"],
                      help="stats=统计 | keywords=关键词排行 | videos=爆款排行 (默认 stats)")
    p_db.add_argument("--limit", type=int, default=20, help="返回条数 (默认 20)")

    args = parser.parse_args()

    # 配置视觉模型
    if getattr(args, "vision_model", "qwen3-vl:4b") != "qwen3-vl:4b":
        import video_intel.utils as utils
        utils.VISION_MODEL = args.vision_model

    cmd = args.command or "analyze"
    if cmd == "analyze":
        _run_analyze(args)
    elif cmd == "search":
        _run_search(args)
    elif cmd == "db":
        _run_db(args)


def _run_analyze(args) -> None:
    from .pipeline import _run_local_file, batch_analyze

    output = Path(args.output)

    # 批量模式 (抖音/小红书主阵地: App 复制分享链接 → txt → 批量拆解)
    if getattr(args, "urls_file", None):
        from pathlib import Path as _P
        urls_file = _P(args.urls_file)
        if not urls_file.exists():
            print(f"❌ urls 文件不存在: {urls_file}")
            raise SystemExit(1)
        results = batch_analyze(
            urls_file, output, model_size=args.model,
            frame_interval=args.frame_interval,
            top_keywords=args.top_keywords, vision=args.vision,
            vision_backend=args.vision_backend, cookies=args.cookies,
            save_db=args.db,
        )
        print(f"\n✅ 批量完成: {len(results)} 条, 报告见 {output}")
        return

    target = args.target
    if target and Path(target).exists():
        result = _run_local_file(Path(target), output, model_size=args.model,
                                 frame_interval=args.frame_interval,
                                 top_keywords=args.top_keywords, vision=args.vision,
                                 vision_backend=args.vision_backend)
        print(f"报告: {result['report_path']}")
    elif target:
        result = run_pipeline(target, output, model_size=args.model,
                              frame_interval=args.frame_interval,
                              top_keywords=args.top_keywords, vision=args.vision,
                              vision_backend=args.vision_backend, cookies=args.cookies,
                              save_db=args.db)
        print(f"报告: {result['report_path']}")
    else:
        print("❌ analyze 需要一个目标: URL、本地文件路径, 或 --urls-file 批量模式。")
        print("   抖音/小红书(主阵地): 复制分享链接存到 txt, video-intel analyze --urls-file links.txt --cookies cookies.txt")
        print("   B站/YouTube: video-intel search \"关键词\" --platform bilibili --top 5")
        raise SystemExit(1)


def _run_search(args) -> None:
    """关键词检索 → 筛选爆款 → 逐个拆解。"""
    from .pipeline import search_and_analyze

    results = search_and_analyze(
        keyword=args.keyword,
        platform=args.platform,
        top=args.top,
        workdir=Path(args.output),
        model_size=args.model,
        frame_interval=args.frame_interval,
        top_keywords=args.top_keywords,
        vision=args.vision,
        vision_backend=args.vision_backend,
        cookies=args.cookies,
        save_db=args.db,
    )
    print(f"\n✅ 共拆解 {len(results)} 条, 报告见 {Path(args.output)}")
    return


def _run_db(args) -> None:
    """数据库查询子命令: stats / keywords / videos。"""
    from .db import db_stats, init_db, top_keywords, top_videos

    init_db()
    if args.action == "keywords":
        rows = top_keywords(limit=args.limit)
        print(f"📊 关键词排行 TOP {len(rows)}:")
        print(f"  {'关键词':<16} {'来源':<6} {'出现次数'}")
        for r in rows:
            print(f"  {r['keyword'][:15]:<16} {r['source']:<6} {r['cnt']}")
    elif args.action == "videos":
        rows = top_videos(limit=args.limit)
        print(f"📊 爆款排行 TOP {len(rows)}:")
        for r in rows:
            mode = "🔍细" if r["mode"] == "vision" else "粗"
            print(f"  [{mode}] {r['title'][:40]} | 播放{r['view_count']} 赞{r['like_count']} | {r['platform']}")
    else:
        s = db_stats()
        print("🗄️ 数据库统计 (data/video-intel.db):")
        for k, v in s.items():
            print(f"  {k:<12} {v} 条")


if __name__ == "__main__":
    main()
