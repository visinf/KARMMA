from torch import nn

   
class TeacherLoss:
    """Task loss for KARMMA teachers.

    Parameters
    ----------
    actions : Dict[str, int]
        Mapping from action target names to the number of classes.
    """
    def __init__(self, actions):
        self.actions = []
        for action, n in actions.items():
            if n is not None:
                self.actions.append(action.lower())
        self.num_actions = len(self.actions)
        self.cross_entropy = nn.CrossEntropyLoss()

    def __call__(self, logits, gt_labels):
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
        # Aggregate losses
        for action in self.actions:
            total_loss += self.cross_entropy(logits[action], gt_labels[action])
        return total_loss / self.num_actions
