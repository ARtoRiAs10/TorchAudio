"""BDD scenarios mirroring tests/bdd/torchaudio.feature."""
import importlib.util
from pathlib import Path

import pytest
from pytest_bdd import given, scenario, then, when

ROOT = Path(__file__).resolve().parents[2]


def load(lesson, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / lesson)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def state():
    return {}


@scenario("torchaudio.feature", "Mel spectrogram shape contract")
def test_mel(): pass


@scenario("torchaudio.feature", "Tiny classifier beats chance on synthetic tones")
def test_clf(): pass


@given("a 1 second 16kHz sine wave")
def given_wave(state):
    from lessons.audio_data import sine_wave

    state["wave"] = sine_wave()


@given("synthetic 220/440/880 Hz tone classes")
def given_tones(state):
    state["ready"] = True


@when("I compute a 64-mel spectrogram")
def when_mel(state):
    state["mel"] = load("02_transforms.py", "l02bdd").mel_spec(state["wave"])


@when("I train the tiny CNN briefly")
def when_train(state):
    state["result"] = load("05_tiny_classifier.py", "l05bdd").train_tiny(epochs=15)


@then("the output shape is 1 x 64 x 81")
def then_shape(state):
    assert tuple(state["mel"].shape) == (1, 64, 81)


@then("test accuracy exceeds chance")
def then_acc(state):
    assert state["result"]["test_accuracy"] > state["result"]["chance"]
