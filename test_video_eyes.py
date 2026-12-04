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



def test_extract_handles_silent_clip_with_samples_after_last_frame(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as temp:
        directory = Path(temp)
        clip = directory / "clip.mp4"
        subprocess.run(
            ["/opt/homebrew/bin/ffmpeg", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=96x64:rate=4:duration=1", "-c:v", "mpeg4", str(clip)],
            check=True, timeout=20,
        )
        monkeypatch.setattr(video_eyes, "ROOT", directory)
        monkeypatch.setattr(video_eyes, "video_fetch", lambda url: {
            "id": video_id(url), "video_path": str(clip), "metadata": {"duration": 1},
        })

        result = video_eyes.video_extract("https://example.com/clip.mp4")

        assert result["transcript"] == []
        assert len(result["frames"]) == 12
        assert result["frames"][-1]["t"] > 0.75
        assert all(Path(frame["path"]).stat().st_size > 0 for frame in result["frames"])
