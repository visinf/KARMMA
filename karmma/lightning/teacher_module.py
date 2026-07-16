from torch import optim
import pytorch_lightning as pl
from karmma.losses.teacher import TeacherLoss
from data.utils.preparation import clean_batch
import torch
from math import cos, pi
from karmma.models.teacher import Teacher
from utils.evaluation import print_and_save_metrics
from utils.helpers import prepare_logits_and_labels


class TeacherModule(pl.LightningModule):
    """Lightning module used to train and evaluate KARMMA_T.

    Parameters
    ----------
    cfg : CfgNode
        Teacher model configuration.
    cfg_train : CfgNode
        Training configuration.
    cfg_data : CfgNode
        Data configuration.
    results_file : str, optional
        Output JSON file used to save test metrics.
    """
    def __init__(self,
                 cfg,
                 cfg_train,
                 cfg_data,
                 results_file=None):
        super(TeacherModule, self).__init__()
        self.teacher = Teacher(cfg, cfg_train, cfg_data)
        self.teacher_loss = TeacherLoss(cfg_data.TOTAL_ACTIONS)
        self.results_file = results_file

    def forward(self, x, force_mod_dropout=False):
        """Run the teacher forward pass.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            Input batch.
        force_mod_dropout : bool, default=False
            If `True`, apply modality dropout even in evaluation mode.

        Returns
        -------
        Dict[str, torch.Tensor]
            Teacher logits for every action head.
        """
        return self.teacher(x=x, force_mod_dropout=force_mod_dropout)

    def on_train_epoch_start(self):
        """Set training state and reset training metrics."""
        self.teacher.train()
        self.teacher.feature_extractors.eval()
        self.train_evaluator.reset()

    def training_step(self, batch):
        """Run one training step.

        Parameters
        ----------
        batch : Dict[str, Any]
            Training batch.

        Returns
        -------
        torch.Tensor
            Training loss.
        """
        # Forward pass
        clean_batch(batch)

        logits = self(batch)
        loss = self.teacher_loss(logits, batch["labels"])

        with torch.no_grad():
            logits, labels = prepare_logits_and_labels(logits,
                                                       batch["labels"],
                                                       self.teacher.cfg_data.SAMPLER.NUM_CLIPS,
                                                       self.teacher.cfg_data.NUM_TEST_CROPS)
            self.train_evaluator.process(logits, labels)
            # Write into tensorboard
            self.log("Train/Loss", loss, on_step=False, on_epoch=True, logger=True, sync_dist=True)
        return loss

    def on_train_epoch_end(self):
        """Log training metrics at the end of an epoch."""
        metrics = self.train_evaluator.evaluate()
        for m in metrics.keys():
            self.log("Train/"f"{m}", metrics[m], on_step=False, on_epoch=True, logger=True, sync_dist=True)

    def on_validation_epoch_start(self):
        """Set validation state and reset validation metrics."""
        self.teacher.eval()
        self.val_evaluator.reset()

    def validation_step(self, batch):
        """Run one validation step.

        Parameters
        ----------
        batch : Dict[str, Any]
            Validation batch.
        """
        # Forward pass
        clean_batch(batch)

        logits = self(batch)
        loss = self.teacher_loss(logits, batch["labels"])

        logits, labels = prepare_logits_and_labels(logits,
                                                   batch["labels"],
                                                   self.teacher.cfg_data.SAMPLER.NUM_CLIPS,
                                                   self.teacher.cfg_data.NUM_TEST_CROPS)
        self.val_evaluator.process(logits, labels)
        self.log("Val/Loss", loss, on_step=False, on_epoch=True, logger=True, sync_dist=True)

    def on_validation_epoch_end(self):
        """Log validation metrics at the end of an epoch."""
        metrics = self.val_evaluator.evaluate()
        for m in metrics.keys():
            self.log("Val/"f"{m}", metrics[m], on_step=False, on_epoch=True, logger=True, sync_dist=True)

    def on_test_epoch_start(self):
        """Set test state and reset test metrics."""
        self.teacher.eval()
        self.test_evaluator.reset()

    def test_step(self, batch):
        """Run one test step.

        Parameters
        ----------
        batch : Dict[str, Any]
            Test batch.
        """
        clean_batch(batch)
        logits = self(
            batch,
            force_mod_dropout=True,
        )

        logits, labels = prepare_logits_and_labels(logits,
                                                   batch["labels"],
                                                   self.teacher.cfg_data.SAMPLER.NUM_CLIPS,
                                                   self.teacher.cfg_data.NUM_TEST_CROPS)
        self.test_evaluator.process(logits, labels)

    def on_test_epoch_end(self):
        """Print and optionally save test metrics at the end of testing."""
        print_and_save_metrics(self.test_evaluator, self.results_file)

    def configure_optimizers(self):
        """Create the optimizer and learning-rate scheduler.

        Returns
        -------
        Tuple[List[Optimizer], List[LRScheduler]]
            Optimizer and scheduler lists expected by PyTorch Lightning.
        """
        optimizer = optim.AdamW(
            [p for p in self.teacher.parameters() if p.requires_grad],
            lr=self.teacher.cfg_train.LR_SCHEDULER.MAX_LEARNING_RATE,
            weight_decay=self.teacher.cfg_train.WEIGHT_DECAY
        )

        def lr_lambda(current_epoch):
            """Compute the multiplicative learning-rate factor for an epoch."""
            epoch = current_epoch - self._restart_epochs
            if epoch < self._warmup_epochs:
                if self._warmup_epochs <= 1:
                    return self._max
                return self._min + epoch*(self._max-self._min)/(self._warmup_epochs-1)

            factor1 = cos(pi/self._cycle_epochs)
            factor2 = cos(pi * (epoch-self._warmup_epochs) / self._cycle_epochs)
            return self._min + (self._max-self._min)/2 * (factor1 + factor2)

        lr_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return [optimizer], [lr_scheduler]
