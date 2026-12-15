# Contributing

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
ruff check lessons tests benchmarks
PYTHONPATH=. python -m pytest tests -q
PYTHONPATH=. python -m lessons.02_transforms
```

Rules: lessons stay synthetic/offline (no downloads in tests); keep upstream notebooks attributed; new topics get a lesson + test. GPL-3.0-or-later (own code).
