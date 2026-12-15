"""Lesson 01: waveforms — generate, save/load WAV, sample-rate basics.

Concept: audio = 1-D float tensor (channels x samples) + sample rate.
Use case: every ASR/TTS/enhancement pipeline starts as waveform IO.
Run: PYTHONPATH=. python -m lessons.01_waveform_io
"""
import math
import tempfile
from pathlib import Path

import torch
import torchaudio


def sine_wave(freq=440.0, seconds=1.0, sr=16000):
    t = torch.arange(int(sr * seconds), dtype=torch.float32) / sr
    return (0.5 * torch.sin(2 * math.pi * freq * t)).unsqueeze(0)


def duration_seconds(waveform, sr):
    return waveform.shape[-1] / sr


def save_wave(path, wave, sr=16000):
    """Save via torchaudio; fall back to stdlib `wave` (16-bit PCM) when
    torchaudio's codec backend (torchcodec/ffmpeg) is unavailable."""
    try:
        torchaudio.save(str(path), wave, sr)
    except Exception:  # noqa: BLE001 - codec backend missing is exactly the fallback case
        import wave as _wave

        pcm = (wave[0].clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
        with _wave.open(str(path), "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
            wf.writeframes(pcm)


def load_wave(path):
    try:
        return torchaudio.load(str(path))
    except Exception:  # noqa: BLE001 - codec backend missing is exactly the fallback case
        import wave as _wave

        with _wave.open(str(path), "rb") as wf:
            sr, n = wf.getframerate(), wf.getnframes()
            raw = wf.readframes(n)
        data = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32767.0
        return data.unsqueeze(0), sr


def roundtrip(path=None):
    path = path or str(Path(tempfile.gettempdir()) / "ta_lesson01.wav")
    wave = sine_wave()
    save_wave(path, wave, 16000)
    loaded, sr = load_wave(path)
    assert sr == 16000 and loaded.shape == wave.shape
    assert torch.allclose(loaded, wave, atol=1e-3)
    return path


def main():
    w = sine_wave()
    print(f"waveform {tuple(w.shape)} @16kHz = {duration_seconds(w, 16000)}s")
    print("roundtrip:", roundtrip())


if __name__ == "__main__":
    main()
