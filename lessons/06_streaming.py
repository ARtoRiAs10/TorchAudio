"""Lesson 06: streaming/chunked processing — process audio in fixed windows.

Concept: long audio is processed in chunks with overlap (streaming ASR front-end shape).
Use case: live transcription, hearing aids, always-on keyword spotting.
Run: PYTHONPATH=. python -m lessons.06_streaming
"""
import torch

from lessons.audio_data import sine_wave


def chunk_waveform(waveform, chunk=16000, hop=8000):
    """Yield (chunk_tensor, start_sample) windows with 50% overlap by default."""
    total = waveform.shape[-1]
    for start in range(0, total, hop):
        piece = waveform[..., start:start + chunk]
        if piece.shape[-1] == 0:
            break
        yield piece, start


def main():
    w = sine_wave(seconds=2.0)  # 32000 samples
    chunks = list(chunk_waveform(w))
    print(f"2s @16k -> {len(chunks)} chunks of <=16000 samples, starts={[s for _, s in chunks]}")


if __name__ == "__main__":
    main()
