"""Evaluate the Avenue pilot alongside the two UCSD-trained spatial models."""
from pathlib import Path

from backend.src.engine.datasets.cuhk_avenue import MANIFEST
from backend.src.engine.evaluation.ucsd_two_scene import CHECKPOINTS, evaluate


if __name__ == "__main__":
    evaluate(
        manifest_path=MANIFEST,
        checkpoints={
            **CHECKPOINTS,
            "avenue_pilot": "experiments/checkpoints/cuhk_avenue_kaggle/best_autoencoder.pt",
        },
        report_path=Path("experiments/results/cuhk_avenue_kaggle_evaluation.json"),
    )
