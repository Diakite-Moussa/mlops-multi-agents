"""Suivi MLflow : paramètres, métriques et tags. Les modèles, eux, vont dans MinIO (compte de l'agent)."""
import os


class MlflowTracker:
    def __init__(self, uri: str | None = None):
        self.uri = uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    def log_run(self, *, experiment: str, run_name: str, params: dict, metrics: dict, tags: dict) -> str:
        import mlflow                      # import tardif : mlflow est lourd, et les tests n'en ont pas besoin

        mlflow.set_tracking_uri(self.uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            return run.info.run_id
