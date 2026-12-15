"""Lesson 03: augmentation — gain, time/frequency masking, speed perturbation.

Concept: augmentation teaches invariance (SpecAugment-style masking, gain, speed).
Use case: robust ASR/command recognition training.
Run: PYTHONPATH=. python -m lessons.03_augmentation
"""
import torch
import torchaudio

from lessons.audio_data import sine_wave


def mel_spec(waveform, sr=16000, n_mels=64):
    return torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=n_mels)(waveform)


def gain_db(waveform, db=-6.0):
    return torchaudio.functional.gain(waveform, db)


def mask_time(mel, time_mask_param=20, freq_mask_param=0):
    tf = torchaudio.transforms.TimeMasking(time_mask_param) if time_mask_param else None
    return tf(mel) if tf else mel


def speed_perturb(waveform, orig_sr=16000, factor=1.1):
    """Speed up by resampling to a fake higher rate then back (pitch+tempo shift)."""
    return torchaudio.functional.resample(waveform, int(orig_sr * factor), orig_sr)


def main():
    w = sine_wave()
    print(f"gain -6dB peak {w.abs().max():.3f} -> {gain_db(w).abs().max():.3f}")
    mel = mel_spec(w)
    masked = torchaudio.transforms.TimeMasking(30)(mel.clone())
    print(f"time-masked mel differs: {not torch.equal(masked, mel)}")
    print(f"speed x1.1 length: {speed_perturb(w).shape}")


if __name__ == "__main__":
    main()
