"""Lesson 04: classification features — log-mel + statistics pooling.

Concept: turn any-length audio into a fixed-size vector (mean+std over time).
Use case: speaker ID, audio tagging, command classification front-ends.
Run: PYTHONPATH=. python -m lessons.04_features
"""
import torch
import torchaudio


def log_mel_stats(waveform, sr=16000, n_mels=40):
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=n_mels)(waveform)
    log_mel = torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)
    mean = log_mel.mean(dim=-1)
    std = log_mel.std(dim=-1)
    return torch.cat([mean, std], dim=-1)


def main():
    from lessons.audio_data import tone_dataset

    X, y = tone_dataset(n_per_class=5)
    feats = log_mel_stats(X)
    print(f"features {tuple(feats.shape)} for {len(y)} clips")


if __name__ == "__main__":
    main()
