# TorchAudio — practice repo (notebooks + core lessons)

Two layers: **upstream torchaudio tutorial notebooks** (`notebook/` — emformer ASR, wav2vec2 forced alignment, Hybrid Demucs music separation, Tacotron2 TTS, SQUIM assessment, MVDR beamforming) for advanced study, and original **core-topic lessons** (`lessons/01–06`) that run offline on synthetic audio with no downloads.

## Lessons (core topics)
| # | Lesson | Concepts | Use case |
|---|---|---|---|
| 01 | `lessons/01_waveform_io.py` | waveform, sample rate, WAV round-trip | pipeline entry points |
| 02 | `lessons/02_transforms.py` | mel spectrogram, MFCC, dB, resample | ASR front-ends |
| 03 | `lessons/03_augmentation.py` | gain, time masking, speed perturbation | robust training |
| 04 | `lessons/04_features.py` | log-mel mean/std pooling | speaker ID, tagging |
| 05 | `lessons/05_tiny_classifier.py` | CNN on log-mel, accuracy vs chance | sound classification |
| 06 | `lessons/06_streaming.py` | chunked window processing | live transcription |

Full index: [`lessons/README.md`](lessons/README.md).

## Quick start
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=. python -m lessons.02_transforms
PYTHONPATH=. python -m lessons.05_tiny_classifier
```

## Tests & benchmarks
```bash
ruff check lessons tests benchmarks
PYTHONPATH=. python -m pytest tests -q     # 8 tests
PYTHONPATH=. python benchmarks/bench.py
```

## Benchmark results (measured — [BENCHMARKS.md](BENCHMARKS.md))
| Metric | Result |
|---|---|
| Mel spectrogram (1s @16kHz) | **1.22 ms/call** |
| MFCC | **1.68 ms/call** |
| Tiny CNN held-out accuracy | **1.000** (chance 0.3333) |

## What improved — X improved Y by doing Z
| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Upstream notebooks only (heavyweight topics, some need downloads/GPU) | Runnable fundamentals path | Added synthetic-data lessons 01–06 covering IO→transforms→augmentation→features→classifier→streaming |
| WAV IO broke without torchcodec/ffmpeg in torchaudio 2.11 | Portable IO lesson | torchaudio-first with stdlib `wave` fallback |
| No tests/CI | 8 tests + CI gate | Shape/contract tests for every lesson + BDD mel/classifier scenarios |

## Deployment
Learning repo — run lessons locally or in any CPU container (`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`). The upstream notebooks targeting ASR/TTS/separation need their models/hardware (see each notebook); nothing here deploys a service.

## Docs & license
[AUDIT.md](AUDIT.md) (upstream attribution) · [BENCHMARKS.md](BENCHMARKS.md) · [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) · [lessons/README.md](lessons/README.md)
License: **GPL-3.0-or-later** for this repo's own code (see [LICENSE](LICENSE)); upstream notebooks keep their original terms (AUDIT.md).
