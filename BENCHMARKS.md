# Benchmarks — TorchAudio

Reproduce: `PYTHONPATH=. python benchmarks/bench.py` (CPU, synthetic 1s sine).

| Operation | Result |
|---|---|
| Mel spectrogram (64 mels, 16kHz×1s) | **1.22 ms/call** |
| MFCC (13 coefficients) | **1.68 ms/call** |
| Tiny CNN test accuracy (synthetic tones, held-out) | **1.000** vs chance 0.3333 (train 0.9688) |
| Tests | **8 passing** (lessons 01–06 + BDD), all offline/synthetic |

Before: only upstream tutorial notebooks (some need model downloads/GPU) and no runnable core-topic lessons or tests. Note: torchaudio 2.11's WAV IO needs torchcodec/ffmpeg — lesson 01 falls back to stdlib `wave` (documented in code).
