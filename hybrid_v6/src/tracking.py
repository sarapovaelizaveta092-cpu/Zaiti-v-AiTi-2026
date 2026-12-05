"""Optional MLflow tracking. Without mlflow installed every call is a silent no-op.

Runs are stored locally in <output>/mlruns unless MLFLOW_TRACKING_URI is set.
View them with:  mlflow ui --backend-store-uri <output>/mlruns
"""
import importlib.util
import json
import os
from pathlib import Path


class Tracker:
    def __init__(self, out, run_name, enabled=True, params=None):
        self.active = enabled and importlib.util.find_spec("mlflow") is not None
        self.mlflow = None
        if not self.active:
            return
        import mlflow
        self.mlflow = mlflow
        if "MLFLOW_TRACKING_URI" not in os.environ:
            mlflow.set_tracking_uri(Path(out, "mlruns").resolve().as_uri())
        mlflow.set_experiment("hybrid_v6")
        mlflow.start_run(run_name=run_name)
        if params:
            self.params(params)

    def params(self, values):
        if self.active:
            flat = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v)
                    for k, v in values.items()}
            self.mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})

    def metric(self, name, value, step=None):
        if self.active and value is not None:
            try:
                self.mlflow.log_metric(name, float(value), step=step)
            except (TypeError, ValueError):
                pass

    def metrics(self, values, step=None, prefix=""):
        for k, v in values.items():
            self.metric(prefix+k, v, step)

    def artifact(self, path):
        if self.active and Path(path).exists():
            self.mlflow.log_artifact(str(path))

    def close(self):
        if self.active:
            self.mlflow.end_run()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
