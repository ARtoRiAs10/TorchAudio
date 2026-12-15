import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(lesson, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / lesson)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_01_roundtrip(tmp_path):
    m = load("01_waveform_io.py", "l01")
    w = m.sine_wave(freq=440)
    assert m.duration_seconds(w, 16000) == 1.0
    path = m.roundtrip(str(tmp_path / "x.wav"))
    assert Path(path).exists()


def test_02_transform_shapes():
    m = load("02_transforms.py", "l02")
    from lessons.audio_data import sine_wave

    w = sine_wave()
    assert m.mel_spec(w).shape == (1, 64, 81)
    assert m.mfcc(w).shape[1] == 13
    assert m.resample(w, 16000, 8000).shape[-1] == 8000


def test_03_augmentation_effects():
    m = load("03_augmentation.py", "l03")
    from lessons.audio_data import sine_wave

    w = sine_wave()
    assert m.gain_db(w, -6.0).abs().max() < w.abs().max()
    assert m.speed_perturb(w, factor=1.1).shape[-1] < w.shape[-1]


def test_04_feature_pooling():
    m = load("04_features.py", "l04")
    from lessons.audio_data import tone_dataset

    X, _ = tone_dataset(n_per_class=3)
    feats = m.log_mel_stats(X)
    assert feats.shape == (9, 1, 80)


def test_05_tiny_classifier_beats_chance():
    m = load("05_tiny_classifier.py", "l05")
    r = m.train_tiny(epochs=20)
    assert r["test_accuracy"] > 0.7 and r["test_accuracy"] > r["chance"]


def test_06_chunking_covers_signal():
    m = load("06_streaming.py", "l06")
    from lessons.audio_data import sine_wave

    w = sine_wave(seconds=2.0)
    chunks = list(m.chunk_waveform(w, chunk=16000, hop=8000))
    assert [s for _, s in chunks] == [0, 8000, 16000, 24000]
    assert all(c.shape[-1] <= 16000 for c, _ in chunks)
