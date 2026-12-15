"""Shared synthetic audio generators (deterministic, no downloads)."""
import math

import torch


def sine_wave(freq=440.0, seconds=1.0, sr=16000, channels=1):
    t = torch.arange(int(sr * seconds), dtype=torch.float32) / sr
    wave = 0.5 * torch.sin(2 * math.pi * freq * t)
    return wave.repeat(channels, 1)


def tone_dataset(n_per_class=40, seconds=0.5, sr=16000, seed=42):
    """3-class synthetic tone classification set: 220Hz / 440Hz / 880Hz sines + noise variants."""
    g = torch.Generator().manual_seed(seed)
    freqs = [220.0, 440.0, 880.0]
    xs, ys = [], []
    for label, f in enumerate(freqs):
        for _ in range(n_per_class):
            jitter = 1.0 + (torch.rand((), generator=g).item() - 0.5) * 0.10
            w = sine_wave(freq=f * jitter, seconds=seconds, sr=sr)
            w = w + 0.02 * torch.randn_like(w) * torch.rand((), generator=g)
            xs.append(w)
            ys.append(label)
    return torch.stack(xs), torch.tensor(ys)
