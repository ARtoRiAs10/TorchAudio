# Torchaudio lessons (core topics, runnable offline)

| # | Lesson | Core concepts | Real-world use |
|---|---|---|---|
| 01 | `01_waveform_io.py` | waveform tensor, sample rate, WAV save/load round-trip (torchaudio with stdlib fallback) | every audio pipeline's entry point |
| 02 | `02_transforms.py` | MelSpectrogram, MFCC, dB scaling, resample | ASR/TTS front-ends, audio tagging |
| 03 | `03_augmentation.py` | gain, SpecAugment-style time masking, speed perturbation | robust speech/command training |
| 04 | `04_features.py` | log-mel + mean/std pooling to fixed vectors | speaker ID, keyword spotting |
| 05 | `05_tiny_classifier.py` | CNN on log-mel, training loop, accuracy vs chance | sound classification prototypes |
| 06 | `06_streaming.py` | chunked/overlapping window processing | live transcription, always-on listening |

Run any lesson: `PYTHONPATH=. python -m lessons.01_waveform_io` (numeric module names are run with `-m`, hence the package-style imports).

Upstream tutorial notebooks remain in `../notebook/` (ASR/emformer, wav2vec2 alignment, Demucs separation, Tacotron2 TTS, SQUIM, MVDR beamforming) — attribution in root AUDIT.md.
