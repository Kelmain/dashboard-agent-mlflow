"""MLflow data layer for the trace dashboard."""
from __future__ import annotations

import mlflow
from mlflow import MlflowClient


def get_experiments(client: MlflowClient | None = None) -> list[dict]:
    """Return all MLflow experiments as a list of id/name dicts.

    Args:
        client: MlflowClient to use. If None, a default client is created.

    Returns:
        List of dicts with 'id' and 'name' keys.
    """
    if client is None:
        client = MlflowClient()
    experiments = client.search_experiments()
    return [{"id": exp.experiment_id, "name": exp.name} for exp in experiments]
