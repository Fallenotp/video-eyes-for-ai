import io
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import video_eyes
from video_eyes import frame_timestamps, parse_transcript, video_id


@pytest.mark.parametrize("url", ["file:///tmp/video.mp4", "javascript:alert(1)", ""])
def test_video_id_rejects_non_web_urls(url):
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        video_id(url)


def test_video_id_is_stable_and_filesystem_safe():
    url = "https://example.com/video?id=1"
    identifier = video_id(url)
    assert video_id(url) == identifier
    assert bytes.fromhex(identifier).hex() == identifier
    assert video_id("https://example.com/video?id=2") != identifier


@pytest.mark.parametrize("requested, count", [(-2, 1), (4, 4), (99, 48)])
def test_frame_timestamps_are_clamped_midpoints(requested, count):
    duration = 12
    interval = duration / count
    timestamps = frame_timestamps(duration, requested)
    assert len(timestamps) == count
    assert timestamps[0] == pytest.approx(interval / 2)
    assert timestamps[-1] == pytest.approx(duration - interval / 2)
    assert all(0 < t < duration for t in timestamps)
    assert [b - a for a, b in zip(timestamps, timestamps[1:])] == pytest.approx(
        [interval] * (count - 1)
    )


def test_whisper_segments_become_timestamped_transcript():
    result = parse_transcript({
        "text": "First. Second.",
        "segments": [
            {"id": 0, "start": 0, "end": 1.25, "text": " First. ", "tokens": [5]},
            {"id": 1, "start": 1.5, "end": 3, "text": " Second."},
        ],
    })
    assert result == [
        {"start": 0, "end": 1.25, "text": "First."},
        {"start": 1.5, "end": 3, "text": "Second."},
    ]
    assert parse_transcript({"segments": []}) == []


def test_extract_replaces_broken_cache_with_real_silent_clip(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as temp:
        directory = Path(temp)
        url = "https://example.com/clip.mp4"
        cache = directory / "work" / video_id(url)
        cache.mkdir(parents=True)
        clip = directory / "clip.mp4"
        subprocess.run(
            [shutil.which("ffmpeg") or shutil.which("ffmpeg", path="/opt/homebrew/bin"), "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=96x64:rate=4:duration=1", "-c:v", "mpeg4", str(clip)],
            check=True, timeout=20,
        )
        monkeypatch.setattr(video_eyes, "ROOT", directory)
        monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("8.8.8.8", 0))])
        (cache / "video").write_text("not a video")
        run = video_eyes._run
        downloads = []

        def fake_download(tool, *args, cwd, timeout):
            if tool != "yt-dlp":
                return run(tool, *args, cwd=cwd, timeout=timeout)
            downloads.append(tool)
            destination = cwd / "video.mp4"
            shutil.copyfile(clip, destination)
            (cwd / "video.info.json").write_text('{"duration": 1}')
            return str(destination)

        monkeypatch.setattr(video_eyes, "_run", fake_download)

        (cache / "video.info.json").write_text('{"duration": 1}')

        result = video_eyes.video_extract(url)

        assert downloads == ["yt-dlp"]
        assert result["transcript"] == []
        assert len(result["frames"]) == 12
        assert result["frames"][-1]["t"] > 0.75
        assert all(Path(frame["path"]).stat().st_size > 0 for frame in result["frames"])


@pytest.mark.parametrize(
    "snapshot_files,offline",
    [(None, "unset"), ((), "unset"), (("config.json",), "unset"),
     (("config.json", "weights.safetensors"), "1"),
     (("config.json", "weights.npz"), "1")],
)
@pytest.mark.parametrize("tool", ["yt-dlp", "ffmpeg", "ffprobe", "mlx_whisper"])
def test_run_uses_path_and_sets_offline_for_snapshot(monkeypatch, tmp_path, snapshot_files, offline, tool):
    monkeypatch.setattr(video_eyes, "ROOT", tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "cache/hf").mkdir(parents=True)
    if snapshot_files is not None:
        revision = (tmp_path / "cache/hf/hub/models--mlx-community--whisper-large-v3-turbo"
                    / "snapshots/revision")
        revision.mkdir(parents=True)
        for name in snapshot_files:
            blob = tmp_path / name
            blob.touch()
            (revision / name).symlink_to(blob)
    executable = tmp_path / tool
    executable.write_text('#!/bin/sh\nprintf "%s|%s" "$HF_HOME" "${HF_HUB_OFFLINE-unset}"\n')
    executable.chmod(0o755)
    assert video_eyes._run(tool, cwd=tmp_path, timeout=5) == f"{tmp_path}/cache/hf|{offline}"


@pytest.mark.parametrize("address", ["127.0.0.1", "169.254.169.254", "10.1.2.3",
                                     "::1", "224.0.0.1", "240.0.0.1", "::"])
def test_fetch_rejects_nonpublic_addresses(monkeypatch, tmp_path, address):
    monkeypatch.setattr(video_eyes, "ROOT", tmp_path)
    monkeypatch.setattr(video_eyes, "_run", lambda *a, **kw: pytest.fail("ran a subprocess"))
    host = f"[{address}]" if ":" in address else address
    with pytest.raises(ValueError, match="public"):
        video_eyes.video_fetch(f"http://{host}/video")


@pytest.mark.parametrize("first_seek", ["error", "empty"])
@pytest.mark.parametrize("broken_cache", [False, True])
def test_extract_recovers_and_uses_positive_duration(monkeypatch, tmp_path, first_seek, broken_cache):
    url = "https://example.com/video"
    monkeypatch.setattr(video_eyes, "ROOT", tmp_path)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("8.8.8.8", 0))])
    directory = tmp_path / "work" / video_id(url)
    directory.mkdir(parents=True)
    source = directory / "video"
    source.write_text("broken" if broken_cache else "clip")
    (directory / "video.info.json").write_text('{"duration": 12.5}')
    monkeypatch.setattr(video_eyes, "_executable", lambda tool: str(tmp_path / tool))
    if broken_cache:
        stale = directory / "transcript.json"
        stale.write_text('[{"text": "old"}]')
        os.utime(stale, (1, 1))
    downloads = []
    seeks = []

    def run(tool, *args, cwd, timeout):
        if tool == "yt-dlp":
            downloads.append(args)
            clip = cwd / "video.mp4"
            clip.write_text("clip")
            (cwd / "video.info.json").write_text('{"duration": 12.5}')
            return str(clip)
        if tool == "ffprobe":
            if Path(args[-1]).read_text() == "broken":
                raise RuntimeError("invalid media")
            return json.dumps({"streams": [{"codec_type": "video", "duration": "0.000000"}],
                               "format": {"duration": "12.5"}})
        assert tool == "ffmpeg"
        retry = "-noaccurate_seek" in args
        seeks.append(retry)
        if not retry and first_seek == "error":
            raise RuntimeError("seek failed")
        Path(args[-1]).write_bytes(b"jpeg" if retry else b"")

    monkeypatch.setattr(video_eyes, "_run", run)
    result = video_eyes.video_extract(url)
    assert result["transcript"] == []
    assert len(downloads) == broken_cache
    if downloads:
        args = downloads[0]
        assert args[args.index("--ffmpeg-location") + 1] == str(tmp_path)
    assert seeks == [False, True] * 12
    assert [frame["t"] for frame in result["frames"]] == frame_timestamps(12.5, 12)


def test_extract_rejects_long_video_before_whisper(monkeypatch, tmp_path):
    monkeypatch.setattr(video_eyes, "ROOT", tmp_path)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("8.8.8.8", 0))])
    url = "https://example.com/long"
    directory = tmp_path / "work" / video_id(url)
    directory.mkdir(parents=True)
    (directory / "video").touch()
    (directory / "video.info.json").write_text("{}")

    def run(tool, *args, **kwargs):
        assert tool == "ffprobe"
        return '{"streams":[{"codec_type":"video","duration":"7201"},{"codec_type":"audio"}]}'

    monkeypatch.setattr(video_eyes, "_run", run)
    with pytest.raises(RuntimeError, match="7200"):
        video_eyes.video_extract(url)


def test_explain_caps_metadata_in_ollama_request(monkeypatch, tmp_path):
    clip = tmp_path / "video"
    monkeypatch.setattr(video_eyes, "video_extract", lambda *a: {
        "video_path": str(clip), "frames": [], "transcript": [],
        "metadata": {"title": "t" * 5000, "description": "d" * 1_000_000, "duration": 12.5},
    })

    class Ollama:
        def open(self, request, timeout):
            messages = json.loads(request.data)["messages"]
            metadata = json.loads(messages[1]["content"])["evidence"]["metadata"]
            assert metadata == {"title": "t" * 4000, "description": "d" * 4000, "duration": 12.5}
            return io.StringIO('{"message":{"content":"Seen"}}')

    monkeypatch.setattr(video_eyes, "build_opener", lambda *a: Ollama())
    assert video_eyes.video_explain("https://example.com/video")["explanation"] == "Seen"
