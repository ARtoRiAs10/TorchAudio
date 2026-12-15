# Security & OWASP checklist

Report via GitHub Security Advisories. All data is synthetic; no user audio is collected.

| OWASP 2021 | Control |
|---|---|
| A03 Injection | No shell/eval; audio files are parsed as data (torchaudio/wave). If you load untrusted audio in your own pipelines, cap duration/sample-rate (see lesson 06 chunking) before feature extraction. |
| A06 Components | torch/torchaudio CPU wheels pinned by range in CI install; Dependabot weekly. Upstream notebooks may download models at runtime — review before running them on untrusted inputs. |
| Privacy | Synthetic tones only in lessons/tests; notebooks' sample data is upstream's. Do not commit private recordings. |
| A05 Misconfiguration | No secrets, no network in lessons/CI paths. |
