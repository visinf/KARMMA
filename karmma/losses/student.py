from torch import nn
import torch.nn.functional as F


class StudentLoss:
    """Task and distillation loss for KARMMA students.

    Parameters
    ----------
    actions : Dict[str, int]
        Mapping from action target names to the number of classes.
    loss_weights : CfgNode
        Loss weights containing `ALPHA` for the CE/KL balance and `TEMPERATURE`
        for KL distillation.
    """
    def __init__(self, actions, loss_weights):
        self.alpha = float(loss_weights.ALPHA)
        self.tau = float(loss_weights.TEMPERATURE)
        self.actions = []
        for action, n in actions.items():
            if n is not None:
                self.actions.append(action.lower())
        self.num_actions = len(self.actions)
        self.cross_entropy = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction="batchmean", log_target=True)

    def ce_loss(self, logits, gt_labels):
        """Compute the average cross-entropy loss over action heads.

        Parameters
        ----------
        logits : Dict[str, torch.Tensor]
            Predicted logits for every action head.
        gt_labels : Dict[str, torch.Tensor]
            Ground-truth labels for every action head.

        Returns
        -------
        torch.Tensor
            Average cross-entropy loss.
        """
        total_loss = 0
        for action in self.actions:
            total_loss += self.cross_entropy(logits[action], gt_labels[action])
        return total_loss / self.num_actions
    
    def kl_loss(self, student_logits, teacher_logits):
        """Compute KL distillation loss over action heads.

        Parameters
        ----------
        student_logits : Dict[str, torch.Tensor]
            Student logits for every action head.
        teacher_logits : Dict[str, torch.Tensor]
            Teacher logits for every action head.

        Returns
        -------
        torch.Tensor
            Average KL loss.
        """
        total_loss = 0
        for action in self.actions:
            target = F.log_softmax(teacher_logits[action] / self.tau, dim=-1)
            pred = F.log_softmax(student_logits[action] / self.tau, dim=-1)
            loss = self.kl_div(pred, target) * (self.tau ** 2)
            total_loss += loss
        return total_loss / self.num_actions
    
    def __call__(self, student_logits, gt_labels, teacher_logits=None):
        """Compute the weighted student loss.

        Parameters
        ----------
        student_logits : Dict[str, torch.Tensor]
            Student logits for every action head.
        gt_labels : Dict[str, torch.Tensor]
            Ground-truth labels for every action head.
        teacher_logits : Dict[str, torch.Tensor], optional
            Teacher logits used when KL distillation is enabled.

        Returns
        -------
        torch.Tensor
            Weighted student loss.
        """
        total_loss = self.ce_loss(student_logits, gt_labels) * self.alpha
        if self.alpha < 1.0:
            if teacher_logits is None:
                raise ValueError("Teacher logits are required when KL loss is enabled.")
            total_loss += self.kl_loss(student_logits, teacher_logits) * (1.0 - self.alpha)
        return total_loss
