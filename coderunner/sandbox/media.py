"""Small, optional FFmpeg front end for the VM. Takes paths and values, never shell fragments."""

from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            "-i",
            str(Path(path).resolve(strict=True)),
        ],
        check=True,
        timeout=15,
        capture_output=True,
    )
    return json.loads(result.stdout)


def _tempo(factor):
    # Chain small resampling steps so that FFmpeg does not skip samples at high speeds.
    while factor > 2:
        yield "atempo=2"
        factor /= 2
    while factor < 0.5:
        yield "atempo=0.5"
        factor *= 2
    yield f"atempo={factor:.12g}"


def transcode(
    source,
    destination,
    *,
    speed=1,
    start=0,
    duration=None,
    size=None,
    subtitles=None,
    mute=False,
    crf=21,
):
    """Create a new H.264 MP4 with optional pitch-preserving retiming, trim, resize and SRT captions.

    Times are in source seconds. Captions are relative to the trimmed output. This convenience
    function handles one video track and the first audio track. Use FFmpeg directly for other layouts.
    """
    src = Path(source).resolve(strict=True)
    dest = Path(destination).absolute()
    if dest.suffix.lower() != ".mp4" or dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new .mp4 path")
    if (
        not math.isfinite(speed)
        or not 0.125 <= speed <= 8
        or not isinstance(crf, int)
        or not 0 <= crf <= 51
    ):
        raise ValueError("Invalid speed or quality")
    if (
        not math.isfinite(start)
        or start < 0
        or (duration is not None and (not math.isfinite(duration) or duration <= 0))
    ):
        raise ValueError("Invalid time interval")
    data = probe(src)
    streams = data["streams"]
    v = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video"
            and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not v:
        raise ValueError("No video stream")
    sound = not mute and any(s["codec_type"] == "audio" for s in streams)
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-protocol_whitelist",
        "file,pipe",
    ]
    if start:
        args.extend(["-ss", str(start)])
    if duration is not None:
        args.extend(["-t", str(duration)])
    args.extend(["-i", str(src), "-map", f"0:{v['index']}"])
    filters = []
    if speed != 1:
        rate = Fraction(v["avg_frame_rate"])
        if rate <= 0 or rate != Fraction(v["r_frame_rate"]):
            raise ValueError("This retiming operation requires a constant frame rate")
        # Preserve every frame. Rounding timestamps to the input timebase before changing
        # cadence can silently drop frames, even when the reported duration looks right.
        output_rate = rate * Fraction(str(speed)).limit_denominator(10000)
        filters += ["settb=AVTB", f"setpts=(PTS-STARTPTS)/{speed:.12g}"]
        args.extend(["-r", str(output_rate)])
    if size is not None:
        w, h = size
        if not all(isinstance(i, int) and 0 < i <= 16384 and not i % 2 for i in (w, h)):
            raise ValueError("Size must contain two even pixel dimensions")
        filters.append(f"scale={w}:{h}")
    if sound:
        args.extend(["-map", "0:a:0", "-c:a", "aac"])
        if speed != 1:
            args.extend(["-af", ",".join(_tempo(float(speed)))])
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / "render.mp4"
        if subtitles is not None:
            captions = Path(subtitles)
            if captions.suffix.lower() != ".srt":
                raise ValueError("Expected an SRT subtitle file")
            shutil.copyfile(captions, Path(tmp) / "captions.srt")
            filters.append(
                "subtitles=captions.srt:force_style='FontSize=24,Alignment=2,Outline=1,Shadow=0'"
            )
        if filters:
            args.extend(["-vf", ",".join(filters)])
        args.extend(
            [
                "-c:v",
                "libx264",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output),
            ]
        )
        subprocess.run(args, cwd=tmp, check=True, timeout=900)
        saved = probe(output)
        kinds = [s["codec_type"] for s in saved["streams"]]
        if kinds.count("video") != 1 or kinds.count("audio") != int(sound):
            raise ValueError("Unexpected output tracks")
        if speed != 1 and not start and duration is None and v.get("nb_frames"):
            video = next(s for s in saved["streams"] if s["codec_type"] == "video")
            if video.get("nb_frames") != v["nb_frames"]:
                raise ValueError("Retiming dropped or duplicated frames")
        dest.hardlink_to(output)
    return {"path": str(dest), "duration": saved["format"]["duration"], "tracks": kinds}


def remove_tones(source, destination, frequencies):
    """Subtract constant sinusoidal components from a 16-bit PCM WAV, per channel.

    Fit arbitrary phases across the entire clip to avoid filter start-up noise.
    Do not infer harmonics: those may contain sound the user wants to keep.
    """
    import wave
    import numpy as np

    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    hz = np.asarray(frequencies, dtype=float)
    with wave.open(str(source), "rb") as audio:
        rate, channels, frames = (
            audio.getframerate(),
            audio.getnchannels(),
            audio.getnframes(),
        )
        if (
            audio.getsampwidth() != 2
            or not 1 <= channels <= 8
            or dest.suffix.lower() != ".wav"
        ):
            raise ValueError("Use 16-bit PCM WAV input and a new .wav output")
        if (
            hz.ndim != 1
            or not 1 <= len(hz) <= 12
            or not np.all((hz > 0) & (hz < rate / 2))
        ):
            raise ValueError(
                "Supply a list of 1 to 12 frequencies below half the sample rate"
            )
        if frames < 2 * len(hz) or frames * min(hz) < rate * 2:
            raise ValueError("Audio too short to isolate the requested tones")

        def chunks():
            audio.rewind()
            for start in range(0, frames, 16384):
                count = min(16384, frames - start)
                samples = np.frombuffer(audio.readframes(count), dtype="<i2").reshape(
                    count, channels
                )
                phase = (
                    np.arange(start, start + count)[:, None] * (2 * np.pi / rate) * hz
                )
                yield samples, np.column_stack((np.sin(phase), np.cos(phase)))

        size = 2 * len(hz)
        gram = np.zeros((size, size))
        data = np.zeros((size, channels))
        for samples, basis in chunks():
            gram += basis.T @ basis
            data += basis.T @ samples
        if np.linalg.cond(gram) > 1e6:
            raise ValueError("Frequencies are too close to separate")
        coeff = np.linalg.solve(gram, data)
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            saved = Path(folder) / "audio.wav"
            with wave.open(str(saved), "wb") as out:
                out.setparams(audio.getparams())
                for samples, basis in chunks():
                    filtered = np.rint(samples - basis @ coeff)
                    if filtered.min() < -32768 or filtered.max() > 32767:
                        raise ValueError("Filtering would clip the audio")
                    out.writeframesraw(filtered.astype("<i2").tobytes())
            with wave.open(str(saved), "rb") as check:
                if check.getparams() != audio.getparams():
                    raise ValueError("Output audio format or duration changed")
            dest.hardlink_to(saved)
