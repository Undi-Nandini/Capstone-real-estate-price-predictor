# Monitoring & Observability

## What's implemented (real, working code)
The FastAPI backend (`backend/main.py`) is instrumented with `prometheus_client`:

- `predictions_total` — counter of successful predictions
- `prediction_errors_total` — counter of failed requests
- `prediction_latency_seconds` — histogram of prediction latency

These are exposed at **`GET /metrics`** in standard Prometheus text format.
You can verify this yourself locally:

```bash
uvicorn backend.main:app --port 8000
curl http://localhost:8000/metrics
```

Structured logging is also implemented (`logging` module, INFO level) for every
prediction request, including a unique `prediction_id`, which is designed to be
ingestible by a log aggregator (see roadmap below).

## What's designed but not deployed (roadmap)
A full production monitoring stack — Prometheus server + Grafana dashboards
scraping `/metrics`, plus an ELK stack (Elasticsearch/Logstash/Kibana) ingesting
the structured logs — was not deployed for this submission, since that requires
standing up and maintaining several long-running services beyond the scope of a
local/solo project.

**Why the code is still "monitoring-ready":** because metrics are already exposed
in Prometheus's scrape format and logs are already structured, wiring up the full
stack later is a deployment/config task, not a code-rewrite:

1. Point a Prometheus server at `http://<host>:8000/metrics` (example `prometheus.yml`
   scrape config in `infrastructure/prometheus.yml`)
2. Add a Grafana data source pointing at that Prometheus instance and build
   dashboards on `predictions_total`, `prediction_errors_total`, and the latency
   histogram
3. Ship logs to Elasticsearch via Filebeat/Logstash and build Kibana views

This is documented as a roadmap item rather than claimed as complete, since it
was not actually stood up and tested for this submission.
