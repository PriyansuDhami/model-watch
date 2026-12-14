# ModelWatch

Group-held-out regression, bounded serving and drift replay.

A tabular-model engineering prototype with training, validation-only selection, physical-configuration-disjoint holdout, a version/schema-aware local API, metadata-only SQLite request logs and reference/current input monitoring.

The UCI Airfoil benchmark has 1,503 rows and 106 physical configurations. The selected gradient-boosting model achieved **2.250 dB MAE** on 315 held-out rows versus **5.385 dB** for the development mean baseline. Read [metrics](reports/metrics.json) and [model card](reports/MODEL_CARD.md). These results are not prospective industrial/acoustic-safety validation.

Data: Brooks, T., Pope, D., and Marcolini, M. (1989), [Airfoil Self-Noise, UCI](https://doi.org/10.24432/C5VW2C), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The acquisition script records the archive hash; raw data/model serialization and request logs are not committed.

After training run `python -m uvicorn app:app --host 127.0.0.1 --port 8023`. POST `/predict` with `{"rows":[{"frequency":1000,"angle":5,"chord":0.15,"velocity":40,"thickness":0.01}]}`. Batches are capped at 256 finite, range-validated rows. `/monitor` accepts 30-1,000 rows and returns KS/effect-size flags, descriptive PSI and range fractions. `/health` reports artifact readiness.

Drift flags require a KS p-value below 0.01/5 and statistic above 0.2. A frequency-times-three **synthetic replay** checks detection, not a production incident. Input distribution change is not proof of performance loss or concept drift. No automatic retraining, cloud deployment, authentication or MLflow registry is claimed. Use only trusted joblib artifacts.

## Reproduce locally

Requires Python 3.12 for the tested environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python model.py
.\.venv\Scripts\python -m pytest -q
```

On Linux/macOS use `.venv/bin/python`. Data downloads require internet; unit/API contract tests use local synthetic fixtures. Generated aggregate reports are committed, while raw data and executable model artifacts are generated locally.

## Verification

The main pipeline and local tests were run on 14 December 2026. The included workflow runs offline tests; its presence alone does not certify a remote CI pass. These are portfolio prototypes, not production deployments. See `reports/environment.json` for the tested runtime.

## Optional container

Train locally first when this project needs an artifact, then `docker build -t model-watch .` and `docker run --rm -p 127.0.0.1:8020:8000 model-watch`. The recipe is provided; a container build/run was not verified in this session. Model artifacts are excluded from Git but included in a local build context when present.
