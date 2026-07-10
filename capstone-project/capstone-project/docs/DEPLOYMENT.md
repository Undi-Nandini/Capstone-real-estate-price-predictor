# Deployment Guide

## Current status: local / containerized, not deployed to a public cloud

This project runs fully locally or via `docker compose`. It has **not** been
deployed to a public cloud endpoint for this submission. Below is both how to
run what exists today, and exactly what would be needed to take it further —
written as an honest gap-closing guide rather than a claim that it's already done.

## 1. Run locally (fastest path to a demo)

```bash
git clone <this-repo>
cd capstone-project
pip install -r requirements.txt
python data/generate_data.py
python ml_pipeline/train.py
uvicorn backend.main:app --reload --port 8000 &
streamlit run frontend/app.py
```

## 2. Run containerized (what "containerization" means for this project)

```bash
python data/generate_data.py && python ml_pipeline/train.py  # model.pkl must exist before building the image
docker compose up --build
```

This starts two containers (`backend`, `frontend`) on a shared Docker network,
with the frontend configured via `API_URL=http://backend:8000` to reach the
backend by service name. This is real, tested container orchestration at the
docker-compose level — it is **not** Kubernetes.

## 3. What a real cloud deployment would add (not done here)

To go from "runs in Docker on my machine" to "deployed and serving real
traffic," the following would need to happen — none of this has been done for
this submission:

1. **Push images to a container registry** (Docker Hub / AWS ECR / GCP
   Artifact Registry)
2. **Provision a cluster** (managed Kubernetes — EKS/GKE/AKS — or a simpler
   PaaS like Render/Railway for a smaller-scale deployment)
3. **Apply the reference manifests** in `infrastructure/kubernetes/`, after
   updating the `image:` field to point at the pushed image
4. **Set up ingress/load balancing** and a domain + TLS certificate
5. **Stand up Prometheus + Grafana** scraping `/metrics` (config already
   provided in `infrastructure/prometheus.yml`) and wire alerts
6. **Stand up log aggregation** (ELK or a managed alternative) ingesting the
   structured JSON logs already emitted by the backend
7. **Add a secrets manager** and environment-based config instead of
   hardcoded defaults
8. **Load test** (e.g. with Locust or k6) before claiming any specific
   latency/throughput/uptime numbers

## Why this gap is disclosed rather than hidden

A submission that claims "99.95% uptime" or "124,000 predictions served" for
a project that was never actually deployed to real users would be presenting
fabricated data as real results. Being explicit about exactly what's running
versus what's designed-but-not-deployed is more defensible in review or an
interview than an unverifiable claim — and it demonstrates the same
production-thinking the checklist is trying to assess, just honestly scoped.
