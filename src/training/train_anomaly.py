"""Backward-compatible wrapper re-exporting train_isolation_forest."""

from src.training.train_isolation_forest import (
    run_isolation_forest_training,
    train_isolation_forest,
)

__all__ = ["train_isolation_forest", "run_isolation_forest_training"]
