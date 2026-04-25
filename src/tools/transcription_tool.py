"""
faster-whisper transcription tool.

Uses CTranslate2 under the hood — no llvmlite / numba / LLVM required.

Device / compute-type defaults:
  CPU  → device=cpu,  compute_type=int8   (fast, low memory)
  GPU  → device=cuda, compute_type=float16

All three can be overridden via env vars:
  WHISPER_MODEL_SIZE   tiny | base | small | medium | large-v2 | large-v3  (default: base)
  WHISPER_DEVICE       cpu | cuda                                            (default: cpu)
  WHISPER_COMPUTE_TYPE int8 | float16 | float32 | int8_float16              (default: auto)
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


def _log(msg: str) -> None:
    """Print a timestamped log line and flush immediately so Jupyter shows it."""
    print(f"[Transcription] {msg}", flush=True)


class TranscriptionInput(BaseModel):
    file_path: str = Field(description="Absolute path to the .mp4 or .m4a file")
    model_size: str = Field(
        default="",
        description=(
            "faster-whisper model size: tiny | base | small | medium | large-v2 | large-v3. "
            "Empty → reads WHISPER_MODEL_SIZE env var (default: base)."
        ),
    )
    device: str = Field(
        default="",
        description=(
            "Compute device: cpu | cuda. "
            "Empty → reads WHISPER_DEVICE env var (default: cpu)."
        ),
    )


class TranscriptionTool(BaseTool):
    name: str = "audio_video_transcription"
    description: str = (
        "Transcribes a .mp4 or .m4a audio/video file to plain text using faster-whisper. "
        "Provide the absolute file path. Returns the full transcript as a string."
    )
    args_schema: Type[BaseModel] = TranscriptionInput

    def _run(
        self,
        file_path: str,
        model_size: str = "",
        device: str = "",
    ) -> str:
        from faster_whisper import WhisperModel

        model_size   = model_size or os.getenv("WHISPER_MODEL_SIZE", "base")
        device       = device     or os.getenv("WHISPER_DEVICE", "cpu")
        default_compute = "int8" if device == "cpu" else "float16"
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", default_compute)

        file_size_mb = Path(file_path).stat().st_size / 1_048_576
        _log(f"Starting  |  file={Path(file_path).name}  ({file_size_mb:.1f} MB)")
        _log(f"Settings  |  model={model_size}  device={device}  compute_type={compute_type}")

        # ── Step 1: audio extraction (mp4 only) ───────────────────────────────
        t0 = time.perf_counter()
        audio_path, tmp_created = self._ensure_audio(file_path)
        if tmp_created:
            extract_secs = time.perf_counter() - t0
            _log(f"Audio extracted to {Path(audio_path).name}  ({extract_secs:.1f}s)")

        # ── Step 2: load model ────────────────────────────────────────────────
        try:
            _log(f"Loading Whisper model '{model_size}' on {device} ...")
            t1 = time.perf_counter()
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            _log(f"Model loaded  ({time.perf_counter() - t1:.1f}s)")

            # ── Step 3: transcribe ────────────────────────────────────────────
            _log("Transcribing — this may take a while for long recordings ...")
            t2 = time.perf_counter()
            segments, info = model.transcribe(audio_path, beam_size=5)

            # Consume the generator, logging every 60 seconds of audio processed
            words: list[str] = []
            last_reported = 0.0
            seg_count = 0
            for seg in segments:
                words.append(seg.text.strip())
                seg_count += 1
                # Report progress every ~60 s of audio time
                if seg.end - last_reported >= 60.0:
                    _log(
                        f"  ... processed up to {seg.end:.0f}s of audio  "
                        f"({seg_count} segments so far)"
                    )
                    last_reported = seg.end

            transcript = " ".join(words)
            transcribe_secs = time.perf_counter() - t2
            total_secs = time.perf_counter() - t0

            _log(
                f"Done  |  audio_duration={info.duration:.1f}s  "
                f"detected_language={info.language} ({info.language_probability:.0%})  "
                f"segments={seg_count}"
            )
            _log(
                f"Timing  |  transcription={transcribe_secs:.1f}s  "
                f"total_wall_time={total_secs:.1f}s"
            )
            _log(f"Transcript length: {len(transcript)} characters")

            return transcript

        finally:
            if tmp_created:
                Path(audio_path).unlink(missing_ok=True)
                _log(f"Temp audio file removed")

    # ── helpers ────────────────────────────────────────────────────────────────

    def _ensure_audio(self, file_path: str) -> tuple[str, bool]:
        """Return (audio_path, was_tmp_created). Extracts audio from .mp4 if needed."""
        path = Path(file_path)
        if path.suffix.lower() == ".m4a":
            return str(path), False

        _log("Extracting audio from .mp4 ...")
        # moviepy 2.x moved VideoFileClip to the top-level package
        from moviepy import VideoFileClip

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        clip = VideoFileClip(str(path))
        clip.audio.write_audiofile(tmp.name, logger=None)
        clip.close()
        return tmp.name, True
