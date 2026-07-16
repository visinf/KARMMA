from weakref import proxy

import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_only

from utils.evaluation import get_evaluator


class TBLogger(TensorBoardLogger):
    """TensorBoard logger that flushes events whenever Lightning asks it to save."""

    @rank_zero_only
    def save(self) -> None:
        """Flush pending TensorBoard events."""
        self.experiment.flush()


class MetricsCallback(Callback):
    """Attach dataset-specific evaluators to a Lightning module.

    Parameters
    ----------
    train_dataset_name : str
        Name of the training dataset.
    validation_dataset_name : str
        Name of the validation dataset.
    test_dataset_name : str
        Name of the test dataset.
    """

    def __init__(self, train_dataset_name: str, validation_dataset_name: str, test_dataset_name: str) -> None:
        super().__init__()
        self.train_dataset_name = train_dataset_name
        self.validation_dataset_name = validation_dataset_name
        self.test_dataset_name = test_dataset_name

    def setup(self, trainer, pl_module, stage: str) -> None:
        """Create evaluators and store them on the Lightning module.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        pl_module : LightningModule
            Module being trained or evaluated.
        stage : str
            Current Lightning stage.
        """
        pl_module.train_evaluator = get_evaluator[self.train_dataset_name]()
        pl_module.val_evaluator = get_evaluator[self.validation_dataset_name]()
        pl_module.test_evaluator = get_evaluator[self.test_dataset_name]()


class LRSchedulerCallback(Callback):
    """Maintain cosine-restart scheduler state across checkpoints.

    Parameters
    ----------
    cfg_lr_scheduler : CfgNode
        Learning-rate scheduler configuration.
    checkpoint_path : str, optional
        Checkpoint path used when resuming training.
    """

    def __init__(self, cfg_lr_scheduler, checkpoint_path=None) -> None:
        super().__init__()
        self.cfg = cfg_lr_scheduler
        self.checkpoint_path = checkpoint_path
        self.save_next = False

    def setup(self, trainer, pl_module, stage: str) -> None:
        """Initialize scheduler state on the Lightning module.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        pl_module : LightningModule
            Module whose scheduler state is initialized.
        stage : str
            Current Lightning stage.
        """
        if self.checkpoint_path is not None:
            self._load_scheduler_state(pl_module)
        else:
            self._init_scheduler_state(pl_module)

        pl_module._save_checkpoint = False
        self.save_next = False

    def _load_scheduler_state(self, pl_module) -> None:
        """Load scheduler metadata from a checkpoint.

        Parameters
        ----------
        pl_module : LightningModule
            Module that receives scheduler metadata.
        """
        last_checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        pl_module._restart_epochs = last_checkpoint["_restart_epochs"]
        pl_module._warmup_epochs = last_checkpoint["_warmup_epochs"]
        pl_module._min = last_checkpoint["_min"]
        pl_module._max = last_checkpoint["_max"]
        pl_module._cycle_epochs = last_checkpoint["_cycle_epochs"]
        pl_module._max_lr = last_checkpoint["_max_lr"]

    def _init_scheduler_state(self, pl_module) -> None:
        """Initialize scheduler metadata from config values.

        Parameters
        ----------
        pl_module : LightningModule
            Module that receives scheduler metadata.
        """
        pl_module._restart_epochs = 0
        pl_module._warmup_epochs = self.cfg.WARMUP_EPOCHS
        pl_module._min = self.cfg.MIN_LEARNING_RATE / self.cfg.MAX_LEARNING_RATE
        pl_module._max = 1.0
        pl_module._cycle_epochs = self.cfg.CYCLE_EPOCHS
        pl_module._max_lr = self.cfg.MAX_LEARNING_RATE

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        """Update restart metadata at the end of an epoch.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        pl_module : LightningModule
            Module containing scheduler metadata.
        """
        pl_module._save_checkpoint = False
        if self.save_next:
            pl_module._save_checkpoint = True
            self.save_next = False

        epoch_in_cycle = trainer.current_epoch - pl_module._restart_epochs + 1
        cycle_boundary = pl_module._warmup_epochs + pl_module._cycle_epochs - 1
        if epoch_in_cycle == cycle_boundary:
            self.save_next = True
            pl_module._restart_epochs = trainer.current_epoch + 1
            pl_module._warmup_epochs = self.cfg.RESTART_EPOCHS + 1
            pl_module._max_lr /= 3.0
            pl_module._max = pl_module._max_lr / self.cfg.MAX_LEARNING_RATE
            pl_module._cycle_epochs *= 2


class CheckpointCallback(ModelCheckpoint):
    """ModelCheckpoint variant that stores scheduler metadata in checkpoints."""

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        """Save top-k and last checkpoints at the end of a training epoch.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        pl_module : LightningModule
            Module being trained.
        """
        if self._should_skip_saving_checkpoint(trainer):
            return
        if not self._should_save_on_train_epoch_end(trainer):
            return

        monitor_candidates = self._monitor_candidates(trainer)
        if self._every_n_epochs >= 1 and (trainer.current_epoch + 1) % self._every_n_epochs == 0:
            self._save_topk_checkpoint(trainer, monitor_candidates)
        self._save_last_checkpoint(trainer, monitor_candidates)

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        """Save a Lightning checkpoint with scheduler state.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        filepath : str
            Destination checkpoint path.
        """
        if trainer.model is None:
            raise AttributeError(
                "Saving a checkpoint is only possible if a model is attached to the Trainer. "
                "Did you call `Trainer.save_checkpoint()` before calling "
                "`Trainer.{fit,validate,test,predict}`?"
            )

        checkpoint = trainer._checkpoint_connector.dump_checkpoint(self.save_weights_only)
        checkpoint["_restart_epochs"] = trainer.lightning_module._restart_epochs
        checkpoint["_warmup_epochs"] = trainer.lightning_module._warmup_epochs
        checkpoint["_min"] = trainer.lightning_module._min
        checkpoint["_max"] = trainer.lightning_module._max
        checkpoint["_cycle_epochs"] = trainer.lightning_module._cycle_epochs
        checkpoint["_max_lr"] = trainer.lightning_module._max_lr

        trainer.strategy.save_checkpoint(checkpoint, filepath, storage_options=None)
        trainer.strategy.barrier("Trainer.save_checkpoint")

        self._last_global_step_saved = trainer.global_step
        self._last_checkpoint_saved = filepath

        if trainer.is_global_zero:
            for logger in trainer.loggers:
                logger.after_save_checkpoint(proxy(self))

    def _save_last_checkpoint(self, trainer, monitor_candidates) -> None:
        """Save or replace the `last.ckpt` checkpoint.

        Parameters
        ----------
        trainer : Trainer
            Active Lightning trainer.
        monitor_candidates : Dict[str, torch.Tensor]
            Metrics used to format checkpoint names.
        """
        if not self.save_last:
            return

        filepath = self.format_checkpoint_name(monitor_candidates, self.CHECKPOINT_NAME_LAST)
        if self._enable_version_counter:
            version_cnt = self.STARTING_VERSION
            while self.file_exists(filepath, trainer) and filepath != self.last_model_path:
                filepath = self.format_checkpoint_name(
                    monitor_candidates,
                    self.CHECKPOINT_NAME_LAST,
                    ver=version_cnt,
                )
                version_cnt += 1

        previous, self.last_model_path = self.last_model_path, filepath
        self._save_checkpoint(trainer, filepath)

        if previous and self._should_remove_checkpoint(trainer, previous, filepath):
            self._remove_checkpoint(trainer, previous)
