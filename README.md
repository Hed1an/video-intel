# video-intel · 短视频镜头语言情报工具

从短视频自动拆解**镜头语言**（景别 / 视角 / 运镜 / 画面内容）与**关键词**，
输出分镜表 + 关键词表。全本地运行，零 API 费用。

> 字幕只告诉你"说了什么"，这个工具告诉你"**怎么拍的**"——
> 拆解同赛道爆款的分镜结构，按自己的业态/能力适配拍摄，而不是照搬。

## 功能

- 🎬 下载视频（yt-dlp 支持 1700+ 站点：抖音 / 小红书 / B站 / YouTube…）
- 🗣️ 语音转录（faster-whisper 本地运行，中文优化）
- 🖼️ 抽帧 + 视觉标注（本地 Ollama，不花一分钱 token）
- 📋 输出**分镜表**（镜头 / 时间 / 景别 / 视角 / 运镜 / 画面 / 口播）+ **关键词表** + 口播全文
- 📦 Markdown 报告 + 结构化 JSON（机器可读，供下游使用）

## 快速开始

```bash
# 安装
git clone https://github.com/<you>/video-intel.git
cd video-intel
uv sync

# 需要本地 Ollama 且已拉取视觉模型
ollama pull qwen3-vl:4b

# 用法 1: 分析网络视频
uv run video-intel "https://www.douyin.com/video/xxxx" -o out/my_video

# 用法 2: 分析本地视频文件（跳过下载）
uv run video-intel ./local.mp4 -o out/my_video

# 用法 3: 只要转录+关键词，不要视觉标注（更快）
uv run video-intel ./local.mp4 -o out/fast --skip-vision
```

## 输出示例

```markdown
# 宠物洗护爆款视频
- 来源: https://...
- 时长: 45 秒

## 关键词
宠物洗澡、泰迪、沐浴露、在家洗、宠物店、吹毛、护毛素、除味

## 分镜表
| 镜头 | 时间 | 景别 | 视角 | 运镜 | 画面 | 口播 |
|---|---|---|---|---|---|---|
| 1 | 00:00 | 特写 | 第一人称POV | 固定 | 狗狗打湿的毛发 | "你家狗洗澡也这样吗" |
| 2 | 00:03 | 中景 | 第三人称旁观 | 固定 | 洗护台操作 | "90%的主人洗法都错了" |
...
```

## 成本控制（钱和时间都是成本）

| 环节 | 做法 | 成本 |
|---|---|---|
| 转录 | faster-whisper 本地（small 模型） | 0 token |
| 视觉标注 | Ollama qwen3-vl 本地 | 0 token |
| 抽帧 | ffmpeg 关键帧采样 | 0 |
| 全样本粗处理 | 每条转录+拆关键词（情报地基，值得做） | 低 |
| TOP 精细化 | 只对最好的 2-3 条做视觉标注 | 低 |

## 依赖

- Python ≥ 3.11（[uv](https://github.com/astral-sh/uv) 管理）
- [ffmpeg](https://ffmpeg.org/)（系统 PATH）
- [Ollama](https://ollama.com/) + `qwen3-vl:4b`（视觉标注）
- faster-whisper、yt-dlp（自动安装）

## 合规说明

- 本工具**不包含任何平台逆向/签名破解代码**，下载依赖 yt-dlp 的公开接口。
- 抖音/小红书等平台对自动化采集有严格限制，请遵守平台条款与当地法律，
  仅用于个人学习研究与获授权的内容分析。**不要**大规模并发采集、出售数据。
- 部分站点需要登录 cookies：`uv run video-intel <url> --cookies cookies.txt`

## License

MIT License
