"""MLflow experiment tracking. Every evaluation, the Spark job and the fine-tuning run log their
parameters, metrics and report files to a local MLflow database (mlflow.db), tagged with the git commit, so results can be
compared run by run (`mlflow ui --backend-store-uri sqlite:///mlflow.db`). If MLflow is not installed or
logging fails, the evaluation still finishes and prints a warning."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_run(experiment, run_name, params=None, metrics=None, artifacts=()):
    if os.environ.get("SCM_MLFLOW", "1") == "0":
        return None
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    try:
        import mlflow
    except ImportError:
        return None
    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tag("git_commit", _commit())
            mlflow.log_params(params or {})
            mlflow.log_metrics({k: float(v) for k, v in (metrics or {}).items()})
            for path in artifacts:
                if Path(path).exists():
                    (mlflow.log_artifacts if Path(path).is_dir() else mlflow.log_artifact)(str(path))
            return run.info.run_id
    except Exception as exc:  # tracking must never break an evaluation
        print(f"[mlflow] logging skipped: {exc}")
        return None


def ratio(text):
    """'23/30' or '14/15 (93.3%)' -> 0.7667"""
    num, den = text.split()[0].split("/")
    return round(int(num) / int(den), 4)
