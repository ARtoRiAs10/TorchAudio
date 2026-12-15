"""Benchmarks — torchaudio transforms + tiny classifier step (CPU, synthetic).
Run: PYTHONPATH=. python benchmarks/bench.py"""
import importlib.util, sys, timeit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


from lessons.audio_data import sine_wave  # noqa: E402

l02 = load("02_transforms")
w = sine_wave()
for label, fn in [("mel_spectrogram", lambda: l02.mel_spec(w)), ("mfcc", lambda: l02.mfcc(w))]:
    n = 200
    dt = timeit.timeit(fn, number=n)
    print(f"{label}: {dt/n*1000:.2f} ms/call")
