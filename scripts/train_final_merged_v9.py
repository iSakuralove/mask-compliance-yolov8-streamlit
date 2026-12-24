"""Fine-tune the merged detector with manually re-annotated object-overlap cases."""

from __future__ import annotations

from pathlib import Path

import train_final_merged as training


WORKSPACE = Path(__file__).resolve().parents[1]
training.DATASET_YAML = WORKSPACE / "datasets" / "merged_mask_final_v4" / "dataset.yaml"
training.INITIAL_WEIGHTS = (
    WORKSPACE
    / "runs_retrain"
    / "yolov8s_final_merged_v8"
    / "weights"
    / "best.pt"
)
training.RUN_NAME = "yolov8s_final_merged_v9"
training.RUN_DIR = training.RUNS_DIR / training.RUN_NAME
training.LR0 = 0.0001


if __name__ == "__main__":
    training.main()
