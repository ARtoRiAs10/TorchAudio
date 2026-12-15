# Changelog

## 1.1.0
- Added `lessons/` 01–06: waveform IO (torchaudio + stdlib fallback), mel/MFCC/resample transforms, augmentation, pooled log-mel features, tiny CNN tone classifier (test acc 1.000 vs chance 0.3333), streaming chunker — all synthetic/offline.
- Index with concepts + use cases in `lessons/README.md`; upstream notebooks retained with attribution note (AUDIT.md).
- Tests: 8 (lessons + BDD). Bench: mel 1.22ms, MFCC 1.68ms per 1s clip (CPU).

## 1.0.0
- Upstream torchaudio tutorial notebooks collection.
