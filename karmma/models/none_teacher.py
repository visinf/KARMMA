import torch.nn as nn


class NoneTeacher(nn.Module):
    """Placeholder teacher used when evaluating KARMMA_S without loading KARMMA_T."""
    def __init__(self, **kwargs):
        super(NoneTeacher, self).__init__()
            
    def forward(self, x, force_mod_dropout=False, sync_student=False, modalities_student=None, drop_scaling_student=None):
        """Return no teacher logits.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            Input batch. It is ignored.
        force_mod_dropout : bool, default=False
            Kept for API compatibility.
        sync_student : bool, default=False
            Kept for API compatibility.
        modalities_student : Sequence[str], optional
            Kept for API compatibility.
        drop_scaling_student : float, optional
            Kept for API compatibility.

        Returns
        -------
        None
            No teacher logits.
        """
        return None
