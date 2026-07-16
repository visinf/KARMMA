from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_


class MHMLP(nn.Module):
    """Multi-head MLP classifier for action prediction.

    This module uses a shared hidden projection followed by one linear prediction head
    per configured action target. Targets whose number of classes is `None` are skipped.

    Parameters
    ----------
    in_features : int
        Size of the input feature vector.
    total_actions : Dict[str, Optional[int]]
        Dict from action target names to number of classes. For example, EK100 uses
        noun and verb heads, while SSv2 uses an action head.
    """
    def __init__(
        self,
        in_features: int,
        total_actions: Dict[str, Optional[int]],
    ) -> None:
        super().__init__()
        hidden_dim = in_features * 2

        self.shared_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
        )
        heads: Dict[str, nn.Linear] = {}
        for action_name, num_actions in total_actions.items():
            if num_actions is not None:
                heads[action_name.lower()] = nn.Linear(hidden_dim, num_actions)
        self.heads = nn.ModuleDict(heads)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize linear and normalization layers.

        Parameters
        ----------
        module : nn.Module
            Module passed by `nn.Module.apply`.
        """
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict logits for every configured action head.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape (..., in_features).

        Returns
        -------
        Dict[str, torch.Tensor]
            Mapping from action target names to logits.
        """
        x = self.shared_layer(x)

        logits = {}
        for action_name, head in self.heads.items():
            logits[action_name] = head(x)

        return logits
