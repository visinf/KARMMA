import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_


class EmbeddingLayer(nn.Module):
    """Project modality tokens and add modality/token-specific embeddings.

    Parameters
    ----------
    input_dim : int
        Input token feature dimension.
    output_dim : int, default=768
        Output token feature dimension used by the fusion block.
    learnable_tokens : int, default=0
        Number of token-specific learnable embeddings. If zero, only the modality
        embedding is used.
    """
    def __init__(self, 
                 input_dim,
                 output_dim=768,
                 learnable_tokens=0):
        super(EmbeddingLayer, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=True)
        trunc_normal_(self.linear.weight, std=0.02)
        nn.init.constant_(self.linear.bias, 0)
        
        self.mod_token = nn.Parameter(torch.zeros(1, 1, output_dim))
        trunc_normal_(self.mod_token, std=0.02)
        
        self.learnable_tokens = None
        if learnable_tokens > 0:
            self.learnable_tokens = nn.Parameter(torch.zeros(1, learnable_tokens, output_dim))
            trunc_normal_(self.learnable_tokens, std=0.02)
        
    def forward(self, x):
        """Embed a modality token sequence.

        Parameters
        ----------
        x : torch.Tensor
            Token tensor of shape (B, NUM_TOKENS, input_dim).

        Returns
        -------
        torch.Tensor
            Embedded tokens of shape (B, NUM_TOKENS, output_dim).
        """
        x = self.linear(x) + self.mod_token
        if self.learnable_tokens is not None:
            x = x + self.match_learnable_tokens(x.shape[1])
        return x

    def match_learnable_tokens(self, num_tokens):
        """Resize token-specific embeddings to a requested sequence length.

        Parameters
        ----------
        num_tokens : int
            Number of tokens in the current modality sequence.

        Returns
        -------
        torch.Tensor
            Token-specific embeddings with shape (1, num_tokens, output_dim).
        """
        if self.learnable_tokens.shape[1] == num_tokens:
            return self.learnable_tokens

        learnable_tokens = self.learnable_tokens.transpose(1, 2)
        learnable_tokens = F.interpolate(
            learnable_tokens,
            size=num_tokens,
            mode="linear",
            align_corners=False,
        )
        return learnable_tokens.transpose(1, 2)
