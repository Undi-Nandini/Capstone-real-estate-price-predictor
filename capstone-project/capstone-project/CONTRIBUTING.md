# Contributing

This started as a solo capstone project, but is structured for others to
build on.

## Setup
```bash
pip install -r requirements.txt
python data/generate_data.py
python ml_pipeline/train.py
```

## Before submitting a change
```bash
flake8 backend/ ml_pipeline/ --max-line-length=120 --extend-ignore=E203
pytest tests/ -v --cov=backend --cov-report=term-missing --cov-fail-under=80
```
Both must pass — this mirrors exactly what the CI workflow
(`.github/workflows/ci.yml`) runs on every push.

## Project conventions
- Preprocessing and model are always bundled in a single `sklearn.Pipeline`
  (see `docs/ARCHITECTURE.md` for why) — don't split them apart.
- New API fields go through Pydantic validation in `backend/main.py`, not
  ad-hoc checks.
- Any new metric should follow the existing `prometheus_client` pattern
  (Counter for counts, Histogram for durations).
- Keep `docs/DEPLOYMENT.md` honest — update it if new infrastructure is
  actually stood up, rather than describing aspirational state as current.
