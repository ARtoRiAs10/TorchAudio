"""Lesson 02: transforms — mel spectrogram, MFCC, resampling, dB scaling.

Concept: models rarely eat raw waveforms; mel/MFCC features compress perceptually.
Use case: ASR front-ends, audio tagging, speaker ID.
Run: PYTHONPATH=. python -m lessons.02_transforms
"""
import torch
import torchaudio

from lessons.audio_data import sine_wave


def mel_spec(waveform, sr=16000, n_mels=64):
    tf = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=n_mels)
    return tf(waveform)


def mfcc(waveform, sr=16000, n_mfcc=13):
    tf = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=n_mfcc)
    return tf(waveform)


def to_db(mel):
    return torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)


def resample(waveform, orig_sr=16000, new_sr=8000):
    return torchaudio.functional.resample(waveform, orig_sr, new_sr)


def main():
    w = sine_wave()
    mel = mel_spec(w)
    print(f"mel {tuple(mel.shape)} mfcc {tuple(mfcc(w).shape)} db_range=({to_db(mel).min():.1f},{to_db(mel).max():.1f})")
    print(f"resample 16k->8k: {tuple(resample(w).shape)}")


if __name__ == "__main__":
    main()
