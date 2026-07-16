import random
from typing import Optional

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from yacs.config import CfgNode

from data.builder import dataset_builder


def seed_worker(worker_id: int) -> None:
    """
    Seed each DataLoader worker independently for reproducibility.

    Parameters
    ----------
    worker_id : int
        Worker process ID.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class DataModule(pl.LightningDataModule):
    """Data module for training, validation, and testing of multimodal egocentric action
    recognition methods.

    Parameters
    ----------
    cfg : CfgNode
        Configuration object defining data module behavior.
    """
    def __init__(self, cfg: CfgNode) -> None:
        super().__init__()
        self.cfg = cfg
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Create dataset instances according to the current stage.

        Parameters
        ----------
        stage : Optional[str], default=None
            Stage indicator provided by PyTorch Lightning. Expected values are:
            - "fit": initialize training and validation datasets.
            - "test": initialize test dataset.
        """
        dataset_cls = dataset_builder[self.cfg.DATA.DATASET_TYPE]

        if stage == "fit":
            self.train_dataset = dataset_cls(cfg=self.cfg.DATA, train=True)
            self.val_dataset = dataset_cls(cfg=self.cfg.DATA, train=False)

        elif stage == "test":
            self.test_dataset = dataset_cls(cfg=self.cfg.DATA, test=True)

    def _build_dataloader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        """Construct a deterministic DataLoader.

        Parameters
        ----------
        dataset : Dataset
            Dataset instance to wrap.
        shuffle : bool
            Whether to shuffle samples.

        Returns
        -------
        DataLoader
            Configured DataLoader instance.
        """
        g = torch.Generator()
        g.manual_seed(self.cfg.TRAIN.SEED)

        num_workers = self.cfg.TRAIN.DATA_LOADER.NUM_WORKERS
        workers_flag = num_workers > 0
        pin_memory = self.cfg.TRAIN.DATA_LOADER.PIN_MEMORY

        return DataLoader(
            dataset,
            batch_size=self.cfg.TRAIN.DATA_LOADER.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            pin_memory=pin_memory,
            persistent_workers=workers_flag,
            generator=g
        )

    def train_dataloader(self) -> DataLoader:
        """Return the training DataLoader.

        Returns
        -------
        DataLoader
            DataLoader for the training dataset.
        """
        return self._build_dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader.

        Returns
        -------
        DataLoader
            DataLoader for the validation dataset.
        """
        return self._build_dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader.

        Returns
        -------
        DataLoader
            DataLoader for the test dataset.
        """
        return self._build_dataloader(self.test_dataset, shuffle=False)
