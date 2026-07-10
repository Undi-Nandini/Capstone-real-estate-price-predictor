# Changelog

All notable changes to this project are documented here.

## [1.0.0] — 2026-07-10

### Added
- Synthetic dataset generator for Hyderabad-area residential properties (`data/generate_data.py`)
- ML training pipeline comparing Linear Regression, Random Forest, and XGBoost (`ml_pipeline/train.py`)
- FastAPI backend with `/api/v1/predict`, `/api/v1/health`, and `/metrics` endpoints
- Streamlit frontend for interactive predictions
- Prometheus metrics instrumentation (counters + latency histogram)
- Structured logging with per-request prediction IDs
- Docker + docker-compose setup for backend and frontend
- GitHub Actions CI pipeline (lint, train, test with coverage gate, Docker build)
- 18 automated tests (API + model), 91% backend coverage
- Reference Kubernetes manifests and Prometheus scrape config (design artifacts, not deployed)
- Documentation: README, ARCHITECTURE, DEPLOYMENT, DATA_PRIVACY

### Model performance
- XGBoost selected as production model: MAE ₹593,290, MAPE 7.60%, R² 0.935
  (see `docs/model_metrics.json` for full comparison)

### Known limitations (see docs/DEPLOYMENT.md and monitoring/README.md)
- Not deployed to a live cloud environment
- No live Kubernetes cluster, Prometheus/Grafana, or ELK stack running
- No formal GDPR compliance audit performed
- Dataset is synthetic, not scraped real-world listings
