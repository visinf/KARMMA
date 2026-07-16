import torch
import torch.nn as nn


class ModalityDropout(nn.Module):
    """Randomly select a non-empty subset of modalities.

    Parameters
    ----------
    num_modalities : int
        Number of available modalities.
    p : float, default=0.5
        Probability of dropping each modality during training or forced dropout.
    """
    def __init__(self,
                 num_modalities, 
                 p=0.5):
        super(ModalityDropout, self).__init__()
        self.num_modalities = num_modalities
        self.p = p

    def forward(self, x, force=False):
        """Apply modality dropout.

        Parameters
        ----------
        x : array-like
            Modality names or modality-aligned values.
        force : bool, default=False
            If `True`, apply dropout even when the module is in evaluation mode.

        Returns
        -------
        Tuple[array-like, float]
            Kept modalities and the dropout scaling factor.
        """
        if (not force and not self.training) or self.num_modalities == 1 or self.p <= 0.:
            return x, 1.

        mask = torch.bernoulli(torch.full((self.num_modalities,), 1-self.p)).bool()

        if torch.all(mask.eq(True)):
            return x, 1.
        if torch.all(mask.eq(False)):
            mask[torch.randint(mask.shape[0], (1,)).item()] = True

        if torch.is_tensor(x):
            x = x[mask.to(x.device)]
        elif isinstance(x, list):
            x = [item for item, keep in zip(x, mask.tolist()) if keep]
        elif isinstance(x, tuple):
            x = tuple(item for item, keep in zip(x, mask.tolist()) if keep)
        else:
            x = x[mask.cpu().numpy()]

        return x, 1./(1. - self.p)
