from torch import optim
import pytorch_lightning as pl
from karmma.losses.student import StudentLoss
from data.utils.preparation import clean_batch
import torch
from math import cos, pi
from karmma.models.none_teacher import NoneTeacher
from karmma.models.student import Student
from karmma.models.teacher import Teacher
from utils.evaluation import print_and_save_metrics
from utils.helpers import load_experiment_cfg, prepare_logits_and_labels, rename_state_dict_keys


class StudentModule(pl.LightningModule):
    """Lightning module used to train and evaluate KARMMA_S.

    Parameters
    ----------
    cfg : CfgNode
        Student model configuration.
    cfg_train : CfgNode
        Training configuration.
    cfg_data : CfgNode
        Data configuration.
    load_teacher : bool, default=True
        Whether to load the teacher model. Evaluation can disable this because the
        teacher is not used by `test_step`.
    results_file : str, optional
        Output JSON file used to save test metrics.
    """
    def __init__(self,
                 cfg,
                 cfg_train,
                 cfg_data,
                 load_teacher=True,
                 results_file=None):
        super(StudentModule, self).__init__()
        self.student = Student(cfg, cfg_train, cfg_data)
        self._init_teacher(cfg.TEACHER_PATH, cfg_train, cfg_data, load_teacher)
        # Criterion intialization
        self.student_loss = StudentLoss(cfg_data.TOTAL_ACTIONS,
                                          cfg_train.LOSS_WEIGHTS)
        self.results_file = results_file

    def _init_teacher(self, teacher_path, cfg_train, cfg_data, load_teacher=True):
        """Initialize the frozen teacher used for distillation.

        Parameters
        ----------
        teacher_path : str or None
            Path to the trained teacher experiment.
        cfg_train : CfgNode
            Training configuration.
        cfg_data : CfgNode
            Data configuration.
        load_teacher : bool, default=True
            Whether the real teacher should be loaded.
        """
        if not load_teacher:
            self.teacher = NoneTeacher()
            return

        if teacher_path is None:
            raise ValueError("TEACHER_PATH is required when training KARMMA_S.")

        cfg_teacher, checkpoint = load_experiment_cfg(teacher_path)
        self.teacher = Teacher(cfg_teacher, cfg_train, cfg_data)
        state_dict = rename_state_dict_keys(torch.load(checkpoint, map_location="cpu")["state_dict"], "teacher")
        self.teacher.load_state_dict(state_dict)
        for _, v in self.teacher.named_parameters():
            v.requires_grad = False
        self.teacher.eval()

    def forward(self, x, force_mod_dropout=False):
        """Run student and synchronized teacher forwards.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            Input batch.
        force_mod_dropout : bool, default=False
            If `True`, apply student modality dropout even in evaluation mode.

        Returns
        -------
        Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor] or None]
            Student logits and teacher logits.
        """
        student_logits, modalities, drop_scaling = self.student(
            x,
            force_mod_dropout=force_mod_dropout,
        )
        with torch.no_grad():
            teacher_logits = self.teacher(
                x,
                force_mod_dropout=False,
                sync_student=True,
                modalities_student=modalities,
                drop_scaling_student=drop_scaling,
            )
        return student_logits, teacher_logits

    def on_train_epoch_start(self):
        """Set training state and reset training metrics."""
        self.student.train()
        self.teacher.eval()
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
        student_logits, teacher_logits = self(batch)
        loss = self.student_loss(student_logits, batch["labels"], teacher_logits)

        with torch.no_grad():
            student_logits, labels = prepare_logits_and_labels(student_logits,
                                                               batch["labels"],
                                                               self.student.cfg_data.SAMPLER.NUM_CLIPS,
                                                               self.student.cfg_data.NUM_TEST_CROPS)
            self.train_evaluator.process(student_logits, labels)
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
        self.student.eval()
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
        student_logits, teacher_logits = self(batch)
        loss = self.student_loss(student_logits, batch["labels"], teacher_logits)

        student_logits, labels = prepare_logits_and_labels(student_logits,
                                                           batch["labels"],
                                                           self.student.cfg_data.SAMPLER.NUM_CLIPS,
                                                           self.student.cfg_data.NUM_TEST_CROPS)
        self.val_evaluator.process(student_logits, labels)
        self.log("Val/Loss", loss, on_step=False, on_epoch=True, logger=True, sync_dist=True)

    def on_validation_epoch_end(self):
        """Log validation metrics at the end of an epoch."""
        metrics = self.val_evaluator.evaluate()
        for m in metrics.keys():
            self.log("Val/"f"{m}", metrics[m], on_step=False, on_epoch=True, logger=True, sync_dist=True)

    def on_test_epoch_start(self):
        """Set test state and reset test metrics."""
        self.student.eval()
        self.test_evaluator.reset()

    def test_step(self, batch):
        """Run one test step.

        Parameters
        ----------
        batch : Dict[str, Any]
            Test batch.
        """
        clean_batch(batch)
        student_logits, _, _ = self.student(
            batch,
            force_mod_dropout=True,
        )

        student_logits, labels = prepare_logits_and_labels(student_logits,
                                                           batch["labels"],
                                                           self.student.cfg_data.SAMPLER.NUM_CLIPS,
                                                           self.student.cfg_data.NUM_TEST_CROPS)
        self.test_evaluator.process(student_logits, labels)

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
            [p for p in self.student.parameters() if p.requires_grad],
            lr=self.student.cfg_train.LR_SCHEDULER.MAX_LEARNING_RATE,
            weight_decay=self.student.cfg_train.WEIGHT_DECAY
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
