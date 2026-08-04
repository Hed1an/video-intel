"""数据库层: SQLite 存储视频情报/赛道情报/客户报告。

设计原则:
- 单文件 (video-intel.db), 零依赖, Python 内置 sqlite3 —— 开源友好, 未来迁 Cloudflare D1 无缝
- 三层数据: videos(视频情报) / track_intel(赛道情报) / customers+reports(客户交付)
- 写路径: run_pipeline 完成后 save_analysis() 自动入库
- 读路径: 按赛道/关键词/爆款排序查询, 供模板 3-5 直接用
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "video-intel.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT UNIQUE,
    title TEXT,
    platform TEXT,            -- bilibili / youtube / douyin / xiaohongshu / local
    duration REAL,
    bgm TEXT,
    view_count INTEGER DEFAULT 0,
    like_count INTEGER DEFAULT 0,
    mode TEXT DEFAULT 'coarse',  -- coarse | vision
    viral_reason TEXT,
    transcript TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
    keyword TEXT,
    source TEXT,              -- 口播 / 评论 / 都出现
    rank INTEGER
);
CREATE TABLE IF NOT EXISTS storyboards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
    idx INTEGER,
    time TEXT,
    景别 TEXT, 视角 TEXT, 运镜 TEXT, 画面 TEXT, 口播 TEXT
);
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER REFERENCES videos(id) ON DELETE CASCADE,
    text TEXT,
    rank INTEGER
);
CREATE TABLE IF NOT EXISTS track_intel (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track TEXT NOT NULL,      -- 赛道: 宠物 / 餐饮 / 汽配 ...
    intel_type TEXT NOT NULL, -- keywords / pain_points / viral_model / 定位卡
    content TEXT,             -- JSON 或 Markdown
    created_at REAL
);
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    track TEXT,
    info TEXT,                -- 资料收集表 JSON
    created_at REAL
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER REFERENCES customers(id),
    report_path TEXT,
    status TEXT DEFAULT 'draft',  -- draft / reviewed / delivered
    review_note TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_keywords_video ON keywords(video_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_keywords_unique ON keywords(video_id, keyword);
CREATE INDEX IF NOT EXISTS idx_track_intel ON track_intel(track, intel_type);
"""


def get_conn(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """建库建表 (幂等)。"""
    conn = get_conn(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def save_analysis(
    result: dict,
    platform: str = "local",
    view_count: int = 0,
    like_count: int = 0,
    db_path: Path = DB_PATH,
) -> int:
    """把 run_pipeline 的返回结果入库。返回 video_id。

    result 期望字段: url/title/duration/bgm/keywords/storyboard/
                      viral_reason/transcript/comments/comment_keywords
    """
    conn = get_conn(db_path)
    video_id: int | None = None
    try:
        url = result.get("url") or f"local:{result.get('title', '')}"
        cur = conn.execute(
            """INSERT INTO videos
               (url, title, platform, duration, bgm, view_count, like_count,
                mode, viral_reason, transcript, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(url) DO UPDATE SET
                 title=excluded.title, duration=excluded.duration,
                 bgm=excluded.bgm, view_count=excluded.view_count,
                 like_count=excluded.like_count, mode=excluded.mode,
                 viral_reason=excluded.viral_reason, transcript=excluded.transcript
               """,
            (
                url,
                result.get("title", ""),
                platform,
                result.get("duration", 0),
                result.get("bgm", ""),
                view_count,
                like_count,
                "vision" if result.get("storyboard") else "coarse",
                result.get("viral_reason", ""),
                result.get("transcript", ""),
                time.time(),
            ),
        )
        video_id = cur.lastrowid or conn.execute(
            "SELECT id FROM videos WHERE url=?", (url,)
        ).fetchone()["id"]

        # 关键词 (含来源标记: 评论词优先)
        conn.execute("DELETE FROM keywords WHERE video_id=?", (video_id,))
        comment_kw = set(result.get("comment_keywords") or [])
        for rank, kw in enumerate(result.get("keywords") or []):
            source = "都出现" if kw in comment_kw else "口播"
            conn.execute(
                "INSERT INTO keywords (video_id, keyword, source, rank) VALUES (?,?,?,?)",
                (video_id, kw, source, rank),
            )
        for rank, kw in enumerate(result.get("comment_keywords") or []):
            conn.execute(
                "INSERT OR IGNORE INTO keywords (video_id, keyword, source, rank) VALUES (?,?,?,?)",
                (video_id, kw, "评论", rank),
            )

        # 分镜表
        conn.execute("DELETE FROM storyboards WHERE video_id=?", (video_id,))
        for r in result.get("storyboard") or []:
            conn.execute(
                """INSERT INTO storyboards
                   (video_id, idx, time, 景别, 视角, 运镜, 画面, 口播)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (video_id, r.get("镜头", 0), r.get("时间", ""), r.get("景别", ""),
                 r.get("视角", ""), r.get("运镜", ""), r.get("画面", ""), r.get("口播", "")),
            )

        # 评论
        conn.execute("DELETE FROM comments WHERE video_id=?", (video_id,))
        for rank, c in enumerate(result.get("comments") or []):
            conn.execute(
                "INSERT INTO comments (video_id, text, rank) VALUES (?,?,?)",
                (video_id, c[:500], rank),
            )

        conn.commit()
    finally:
        conn.close()
    return video_id or 0


def save_track_intel(track: str, intel_type: str, content: str, db_path: Path = DB_PATH) -> None:
    """存赛道情报 (关键词表/痛点清单/特点模型/定位卡)。"""
    conn = get_conn(db_path)
    try:
        conn.execute(
            "INSERT INTO track_intel (track, intel_type, content, created_at) VALUES (?,?,?,?)",
            (track, intel_type, content, time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def get_track_intel(track: str, intel_type: str, limit: int = 5, db_path: Path = DB_PATH) -> list[dict]:
    """取赛道情报 (按时间倒序)。"""
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT intel_type, content, created_at FROM track_intel "
            "WHERE track=? AND intel_type=? ORDER BY created_at DESC LIMIT ?",
            (track, intel_type, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def top_keywords(track: str | None = None, limit: int = 30, db_path: Path = DB_PATH) -> list[dict]:
    """跨视频关键词统计 —— 情报层"全样本词频分布"的数据库版。

    track 为空 = 全库统计; 指定 = 该赛道 (通过 videos.platform 无赛道字段,
    暂按全库, 赛道维度用 track_intel 或后续加 videos.track 列)。
    """
    conn = get_conn(db_path)
    try:
        sql = (
            "SELECT keyword, source, COUNT(*) AS cnt FROM keywords "
            "GROUP BY keyword, source ORDER BY cnt DESC, keyword LIMIT ?"
        )
        rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def top_videos(limit: int = 20, db_path: Path = DB_PATH) -> list[dict]:
    """按播放量取爆款排序 (若 view_count 有数据)。"""
    conn = get_conn(db_path)
    try:
        rows = conn.execute(
            "SELECT title, platform, view_count, like_count, duration, bgm, "
            "viral_reason, mode, created_at FROM videos "
            "ORDER BY view_count DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def db_stats(db_path: Path = DB_PATH) -> dict:
    """库概览: 各表行数。"""
    conn = get_conn(db_path)
    try:
        stats = {}
        for t in ["videos", "keywords", "storyboards", "comments",
                  "track_intel", "customers", "reports"]:
            stats[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return stats
    finally:
        conn.close()
