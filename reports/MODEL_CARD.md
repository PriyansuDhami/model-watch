# ModelWatch model card

Airfoil self-noise regression on 1503 historical observations. Whole physical configurations are held out across development/test; frequency sweeps from one configuration remain together. This is stronger than a naive random row split but not a prospective industrial validation.

Selected hist_gradient on validation MAE; held-out MAE 2.250 dB versus 5.385 dB mean baseline. No operational acoustic-safety claim is made.

Monitoring compares reference and current feature windows using KS tests with a Bonferroni/effect-size rule, descriptive PSI and range fractions. A synthetic frequency-times-three replay tests the detector. Input drift does not establish concept drift or accuracy degradation; delayed labels are needed for performance monitoring. No automatic retraining or promotion.

The API is a local prototype with bounded requests, version/schema responses and metadata-only SQLite request logs. It does not provide authentication, a public production deployment, durable distributed telemetry or MLflow registry integration. Expose it only on localhost. Joblib artifacts are executable serialization and must be trusted.
