"""Optional local voice round trip. No microphone, speaker playback, owner files or paid inference."""

import asyncio
import json
import pathlib
import re
import shutil
import tempfile
import wave

from coderunner.voice.apple import AppleSpeech
from coderunner.voice.common import joined, ffmpeg
from coderunner.voice.tts import Speaker


async def check():
    sample = "The green bicycle is beside the garden gate."
    results = {"text_to_speech": "unavailable", "transcribe": "unavailable"}
    with tempfile.TemporaryDirectory() as tmp:
        speaker = Speaker({"tts": "say"}.get, tmp_root=tmp)
        if not speaker.available():
            return results
        wav = pathlib.Path(tmp) / "sample.wav"
        spoken = await speaker.speak(sample)
        await ffmpeg(shutil.which("ffmpeg"), ["-i", spoken, "-ar", "16000", "-ac", "1", str(wav)])
        with wave.open(str(wav)) as f:
            seconds = f.getnframes() / f.getframerate()
            samples = memoryview(f.readframes(f.getnframes())).cast("h")
            results["text_to_speech"] = (
                "passed" if 1 < seconds < 15 and max(samples, default=0) > 200 else "failed"
            )
        apple = AppleSpeech("en-US", timeout=60)
        if apple.possible() and results["text_to_speech"] == "passed":
            locales = json.loads(await apple._call("locales", timeout=45))
            if "en-US" in locales["installed"]:
                answer = joined(await apple.segments(wav, pathlib.Path(tmp)))

                def words(text):
                    return re.findall("[a-z]+", text.lower())

                results["transcribe"] = "passed" if words(answer) == words(sample) else "failed"
    return results


if __name__ == "__main__":
    results = asyncio.run(check())
    print(json.dumps(results))
    raise SystemExit(int(set(results.values()) != {"passed"}))
