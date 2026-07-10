# Architecture

## System overview

```
┌─────────────┐      HTTP/JSON      ┌──────────────────┐      loads      ┌──────────────┐
│  Streamlit  │  ───────────────►   │   FastAPI         │  ───────────►  │  model.pkl    │
│  Frontend   │  ◄───────────────   │   Backend          │                │  (XGBoost      │
│  (port 8501)│      prediction      │   (port 8000)      │                │   pipeline)    │
└─────────────┘                      └──────────────────┘                └──────────────┘
                                              │
                                              │ exposes
                                              ▼
                                      ┌──────────────────┐
                                      │  /metrics          │
                                      │  (Prometheus text  │
                                      │   format)           │
                                      └──────────────────┘
```

## Data flow

1. **Offline (training time):** `data/generate_data.py` produces
   `data/house_prices.csv` → `ml_pipeline/train.py` loads it, splits
   train/test, fits a `ColumnTransformer` (StandardScaler for numeric
   features, OneHotEncoder for categorical features) feeding into one of
   three regressors, evaluates all three, and persists the best pipeline
   (preprocessing + model bundled together via `sklearn.pipeline.Pipeline`)
   to `backend/model.pkl` using `joblib`.

2. **Online (request time):** The Streamlit frontend collects property
   details from the user, POSTs JSON to `/api/v1/predict`. FastAPI validates
   the payload with Pydantic (rejecting negative areas, zero bedrooms, etc.
   with HTTP 422), builds a single-row DataFrame, and calls
   `pipeline.predict()`. The same `ColumnTransformer` fitted at training
   time is used, so preprocessing at inference exactly matches training —
   this is the reason the pipeline is persisted as one object rather than
   saving the model and preprocessing separately.

3. **Observability:** Every prediction increments Prometheus counters and
   records latency in a histogram, and logs a structured line with a unique
   `prediction_id`. `/metrics` exposes these in Prometheus's scrape format.

## Why these model choices

Three models were deliberately chosen to span a spectrum:
- **Linear Regression** — a fast, interpretable baseline
- **Random Forest** — a bagged tree ensemble, handles non-linearity and
  interactions without much tuning
- **XGBoost** — a boosted tree ensemble, typically the strongest performer
  on structured/tabular data like this

XGBoost won on both R² (0.935 vs 0.921/0.918) and MAE, which matches the
general expectation that gradient boosting outperforms both a linear
baseline and a single-pass random forest on tabular regression tasks with
non-linear feature interactions (e.g. area × location premium).

## Why a single ColumnTransformer + Pipeline, not manual preprocessing

Bundling preprocessing and the model into one `sklearn.Pipeline` avoids a
common production bug: train/serve skew, where the preprocessing logic used
in a notebook subtly differs from what's reimplemented in the API. Because
`backend/main.py` calls `pipeline.predict(input_df)` on the exact same
Pipeline object that was fit during training, this class of bug is
eliminated by construction.

## Scaling considerations (design notes, not load-tested)

The backend is stateless (no session state, no local disk writes besides
reading the model file once at startup), so it is designed to scale
horizontally behind a load balancer — this is what the reference Kubernetes
`Deployment` with `replicas: 3` in `infrastructure/kubernetes/` models. This
has not been load-tested against real traffic, so specific throughput
numbers are not claimed.
