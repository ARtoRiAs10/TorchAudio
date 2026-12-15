# AUDIT — TorchAudio (SKILL.md Phase 0; Module C practice)

Detected: **collection of upstream torchaudio tutorial notebooks** (emformer ASR, wav2vec2 forced alignment, Hybrid Demucs, Tacotron2, SQUIM, MVDR beamforming) + requirements.txt, minimal README. No first-party lessons/tests.

## What this pass adds (doesn't remove upstream notebooks)
- `lessons/01-06` — original, compact, runnable core-topic lessons (waveform IO, transforms, augmentation, pooled features, tiny CNN classifier, streaming chunks) on synthetic data — the fundamentals the advanced notebooks assume. Index with concepts + real-world uses in `lessons/README.md`.
- **Attribution**: `notebook/` files are upstream torchaudio examples kept for reference; check upstream licences before redistributing them commercially. This repo's own code is GPL-3.0.
- **Codec reality check**: torchaudio 2.11 WAV save/load goes through torchcodec (needs ffmpeg libs); lesson 01 tries torchaudio then falls back to stdlib `wave` 16-bit PCM so it runs anywhere.
- CI runs lessons tests on CPU torch (no downloads: synthetic tones only, weights=None-free).

Gates: ruff ✓ | pytest 8 ✓ | bench mel 1.22ms / mfcc 1.68ms ✓ | lessons 01-06 all execute ✓
