"""video-intel: 从短视频拆解镜头语言与关键词的本地工具。

流水线: 下载 → 转录(Whisper) → 抽帧(ffmpeg) → 视觉标注(本地 Ollama) → 分镜表+关键词表
全本地运行, 不依赖云端 API。
"""

__version__ = "0.1.0"
