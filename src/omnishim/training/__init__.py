"""omnishim.training - one data layer and one entry point for every model family.

    from omnishim.training import Dataset, TrainConfig, run_training

    data = Dataset.from_folder("cells/").with_group_split((0.8, 0.1, 0.1), seed=1)
    data.to_manifest("all.csv")
    run_training(TrainConfig(family="cellpose3", train="all.csv", weights="bact_phase_cp3", out="run1"))

The command line equivalents are "omnishim data ..." and "omnishim train ...".
"""

from __future__ import annotations

from .data import Dataset, LoadedData, Sample, read_image, read_label
from .select import select_best
from .trainers import FAMILIES, RECIPES, TrainConfig, TrainResult, run_training

__all__ = ["Dataset", "FAMILIES", "LoadedData", "RECIPES", "Sample", "TrainConfig", "TrainResult",
           "read_image", "read_label", "run_training", "select_best"]
