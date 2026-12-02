# Production MLOps Model Factory

A local reference implementation for binary model lifecycle management. Train two independent models, record reproducible holdout results, approve eligible versions, deploy one version per use case, and roll back using the deployment history.

```powershell
python -m pip install -r requirements.txt httpx==0.28.1
python -m unittest -v
python factory.py --db models.db train maintenance
python factory.py --db models.db train churn
python factory.py --db models.db approve maintenance --version VERSION
python factory.py --db models.db deploy maintenance --version VERSION
python -m uvicorn app:app --host 127.0.0.1 --port 8080
```

The returned version is derived from the model artifact. A seeded stratified holdout measures ROC AUC and Brier score. Scaling is fitted on training rows only. The maintenance features exclude identifiers and failure-mode labels. The churn demonstration excludes age group. These public datasets are benchmarks, and neither result is evidence of production generalization.

POST numeric feature values in the declared order under `features` to `/{use_case}/predict`. POST at least ten feature rows under `rows` to `/{use_case}/drift`. Drift is a batch standardized mean-shift diagnostic, with flags above one training standard deviation. The service does not store request inputs.

Run `python factory.py --db models.db rollback maintenance` after deploying two approved versions. Install `requirements-mlflow.txt` and pass `--mlflow-uri sqlite:///mlflow.db` to training to log metrics and the JSON model in MLflow. The local SQLite registry is the source of truth for approvals and deployments.

A Dockerfile packages the inference service. Mount a writable local directory at `/data` and publish the port only on loopback. Keep the registry and MLflow artifacts outside the Git repository. Add authentication and deployment controls before sharing the service.

Datasets are downloaded from UCI at training time under CC BY 4.0. See [AI4I Predictive Maintenance](https://doi.org/10.24432/C5HS5C) and [Iranian Churn](https://doi.org/10.24432/C5JW3Z).
