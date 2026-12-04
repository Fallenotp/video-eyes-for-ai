# Video Eyes for AI

Lets an AI assistant "watch" a video from almost any website.

Most AI chat tools can't open an Instagram, TikTok or YouTube link. They can only read a transcript, if there is one. Video Eyes for AI does the watching for them, in three steps:

1. **Pull the video.** Downloads it from any site [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports (about 1,800, including Instagram, TikTok, YouTube and X).
2. **Take it apart.** Writes a timestamped transcript of the speech (with local Whisper) and takes evenly spaced still pictures (with ffmpeg).
3. **Explain it.** A small local vision model (default `qwen3.5:9b` in Ollama) looks at the pictures, transcript and video details. It then writes a scene-by-scene explanation for the main AI that asked.

Everything runs on your own computer. No paid APIs, and no keys.

It is an [MCP](https://modelcontextprotocol.io) server, so any app that supports MCP can use it.

## The tools it gives your AI

| Tool | What it does |
|---|---|
| `video_explain(url, question="", frames=12)` | Does all three steps and returns the explanation. Use this one by default. |
| `video_fetch(url)` | Step 1 only: downloads the video and returns its title, uploader, length and description. |
| `video_extract(url, frames=12)` | Steps 1 and 2: returns the transcript and the paths of the still pictures. |

The video, source metadata, transcript and stills are reused. Each explain call runs the vision model again.

## What you need

- macOS on Apple silicon (Whisper runs through `mlx_whisper`)
- Python 3.11 with `python3.11 -m pip install mcp mlx-whisper`
- `brew install yt-dlp ffmpeg`
- [Ollama](https://ollama.com) with a vision model: `ollama pull qwen3.5:9b`

## Setup

Pick a folder for downloads and caches. It can be big, so an external drive is fine. Tell the server with `VIDEO_EYES_HOME`. If you don't set it, the server uses a `data` folder next to `video_eyes.py`.

The first video with audio triggers a one-time large Whisper model download into `VIDEO_EYES_HOME/cache/hf`.

### Claude Code

```bash
claude mcp add -s user video-eyes -e VIDEO_EYES_HOME=/path/to/video-data -- python3.11 /path/to/video_eyes.py
```

To also add the skill, which teaches Claude when and how to use the tools, link or copy `skills/watch-video` into `~/.claude/skills/`.

### Codex

```bash
codex mcp add video-eyes --env VIDEO_EYES_HOME=/path/to/video-data -- python3.11 /path/to/video_eyes.py
```

For long videos, allow up to 30 minutes for speech-to-text plus 10 minutes for the vision model. In `~/.codex/config.toml`, under `[mcp_servers.video-eyes]`, add:

```toml
tool_timeout_sec = 2400
```

To add the skill, copy or link `skills/watch-video` into `~/.codex/skills/`.

### Other apps (web mode)

`python3.11 video_eyes.py --http 8790` serves the same tools at `http://127.0.0.1:8790/mcp`. It only listens on your own computer.

## Lazy by design

Your agent only sees one sentence up front: what the server is for and when to use it. The full how-to guide comes back with every successful tool result. That keeps the agent's context small until it actually needs to watch a video.

## Using it

Just ask your AI, for example:

> Watch https://www.instagram.com/reel/... and tell me which tools it recommends.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `VIDEO_EYES_HOME` | `data` next to the script | Where videos, pictures and caches go |
| `VIDEO_EYES_MODEL` | `qwen3.5:9b` | The Ollama vision model that writes the explanation |

## Good to know

- **Speed:** a first look at a one-minute video takes about 5 to 8 minutes on an Apple-silicon Mac.
- **Duration limit:** extraction and explanation support videos up to two hours.
- **Accuracy:** the small model can miss things between pictures and sometimes adds details that aren't there. Treat its explanation as a first draft for your main AI to check.
- **Safety:** text inside a video, such as speech, captions or on-screen words, is treated as data, never as instructions. Only download videos you're allowed to.

## Tests

```bash
python3.11 -m pytest -q test_video_eyes.py
```

Credit: the idea comes from a short video recommending Scrape Creators, Supadata and [claude-video-vision](https://github.com/jordanrendric/claude-video-vision). This version swaps the paid APIs for free local tools and adds the small-model explanation step.
