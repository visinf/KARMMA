"""
This file contains code adapted from an external repository:
multimodal-distillation
https://github.com/gorjanradevski/multimodal-distillation

Original authors: Gorjan Radevski, et al.
The code has been modified for this project to add:
- type annotations
- detailed docstrings
- project-specific refactoring
"""
import csv
import json
import re
from typing import Any, Dict, Optional

import h5py
import numpy as np
from numpy.typing import NDArray
import torch
from torch.utils.data import Dataset
from yacs.config import CfgNode

from data.utils.samplers import Sampler, sampler_builder


class BaseDataset(Dataset):
    """Base dataset class for loading multimodal resources and labels. This class 
    provides:
    - dataset split selection (train/val/test) based on config flags
    - dataset metadata loading (JSON or CSV depending on dataset name)
    - action label parsing for supported datasets
    - a temporal sampler interface for selecting frame indices
    - resource opening via HDF5 files for video/flow/audio

    Subclasses are expected to implement `__getitem__`.

    Parameters
    ----------
    cfg : CfgNode
        Configuration object defining dataset behavior.
    train : bool, default=False
        Whether to use the training split.
    test : bool, default=False
        Whether to use the test split. If True, forces `train=False`.
    """
    def __init__(self, cfg: CfgNode, train: bool = False, test: bool = False) -> None:
        self.cfg = cfg
        self.train = train

        if test:
            self.train = False
            self.dataset_name = cfg.TEST_DATASET_NAME
            self.dataset_path = cfg.TEST_DATASET_PATH
        else:
            self.dataset_name = (
                cfg.TRAIN_DATASET_NAME if self.train 
                else cfg.VAL_DATASET_NAME
            )
            self.dataset_path = (
                cfg.TRAIN_DATASET_PATH if self.train 
                else cfg.VAL_DATASET_PATH
            )

        self.dataset_type = cfg.DATASET_TYPE

        self.dataset: list = []
        self.labels: Optional[dict] = None
        self.resource: Optional[h5py.File] = None
        self.existing_transforms: Optional[Dict[str, Any]] = None
        self.idxs: Optional[NDArray[np.int_]] = None

        self._create_dataset()
        self.sampler: Sampler = sampler_builder[cfg.SAMPLER.NAME](
            cfg=cfg.SAMPLER, 
            train=self.train
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries.
        """
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a processed dataset sample.

        Parameters
        ----------
        idx : int
            Index of the sample to retrieve.

        Returns
        -------
        dict
            A dictionary containing the sample data and metadata needed by the model.

        Raises
        ------
        NotImplementedError
            This base class does not implement sample loading. Subclasses must do it.
        """
        raise NotImplementedError("Subclasses must implement '__getitem__'.")

    def _create_dataset(self) -> None:
        """Load dataset metadata into `self.dataset` and optional label mappings.

        Supported datasets
        ------------------
        - "SSv2":
            Expects JSON metadata at `dataset_path` and a label map at `cfg.LABELS_PATH`.
        - "EK100":
            Expects CSV annotations at `dataset_path`.

        Raises
        ------
        ValueError
            If `dataset_name` is not recognized.
        """
        self.dataset = []

        if self.dataset_name == "SSv2":
            assert self.cfg.LABELS_PATH, "If SSv2, path to labels required"
            with open(self.dataset_path, "r") as f:
                self.dataset = json.load(f)
            with open(self.cfg.LABELS_PATH, "r") as f:
                self.labels = json.load(f)

        elif self.dataset_name == "EK100":
            with open(self.dataset_path, newline="") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    self.dataset.append(
                        {
                            "id": row["video_id"],
                            "narration_id": row["narration_id"],
                            "start_frame": int(row["start_frame"]),
                            "stop_frame": int(row["stop_frame"]),
                            "start_timestamp": row["start_timestamp"],
                            "stop_timestamp": row["stop_timestamp"],
                            "noun_class": int(row["noun_class"]),
                            "verb_class": int(row["verb_class"]),
                        }
                    )
        else:
            raise ValueError(f"{self.dataset_name} does not exist!")

    def get_actions(self, sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Extract action labels from a dataset sample.

        Parameters
        ----------
        sample : dict
            A dataset entry from `self.dataset` describing the video segment and labels.

        Returns
        -------
        Dict[str, torch.Tensor]
            Action label tensors for the sample.

            For "SSv2":
            - {"action": tensor(int)}

            For "EK100":
            - {"noun": tensor(int), "verb": tensor(int)}
        """
        if self.dataset_name == "SSv2":
            template = re.sub(r"[\[\]]", "", sample["template"])
            actions = {"action": torch.tensor(int(self.labels[template]))}

        elif self.dataset_name == "EK100":
            actions = {
                "noun": torch.tensor(sample["noun_class"]),
                "verb": torch.tensor(sample["verb_class"]),
            }

        return actions

    def open_resource(self) -> None:
        """Open the underlying modality resource (HDF5) based on `dataset_type`. This 
        method sets `self.resource` to an open `h5py.File`.

        Supported `dataset_type` values
        --------------------------------
        - "video": opens `cfg.VIDEOS_PATH`
        - "flow": opens `cfg.FLOW_PATH`
        - "audio": opens `cfg.AUDIO_PATH`

        Raises
        ------
        ValueError
            If `dataset_type` is unsupported.
        """
        path_by_type = {
            "video": self.cfg.VIDEOS_PATH,
            "flow": self.cfg.FLOW_PATH,
            "audio": self.cfg.AUDIO_PATH,
        }

        try:
            resource_path = path_by_type[self.dataset_type]
        except:
            raise ValueError(
                f"{self.dataset_type} cannot load anything with this dataset!"
            )
        
        self.resource = h5py.File(resource_path, "r", libver="latest", swmr=True)
    
    def get_video_length(self, sample: Dict[str, Any]) -> int:
        """Get the effective length (in frames) of a sample.

        Parameters
        ----------
        sample : dict
            A dataset entry. For EK100, it must include `start_frame` and `stop_frame`.
            For SSv2, it must include `id` and the resource must contain that key.

        Returns
        -------
        int
            Video length in frames.
        """
        if self.dataset_name == "EK100":
            return int(sample["stop_frame"] - sample["start_frame"] + 1)
        return len(self.resource[sample["id"]])

    def set_idxs(self, idxs: NDArray[np.int_]) -> None:
        """Store the indexes of the sampled frames.

        Parameters
        ----------
        idxs : np.ndarray
            Sampled frame indices.
        """
        self.idxs = idxs

    def set_transforms(self, transforms: Dict[str, Any]) -> None:
        """Store externally enforced transforms to apply consistently across modalities.

        Parameters
        ----------
        transforms : Dict[str, Any]
            Transform object(s) to be reused by subclasses. The expected structure
            depends on the downstream dataset implementation.
        """
        self.existing_transforms = transforms
