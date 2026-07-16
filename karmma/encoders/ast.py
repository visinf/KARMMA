from typing import Any

import torch
import torch.nn as nn
import timm
from timm.models.layers import to_2tuple, trunc_normal_

from data.utils.preparation import get_normalizer


class PatchEmbed(nn.Module):
    """Patch embedding layer used to adapt DeiT to spectrogram inputs.

    Parameters
    ----------
    img_size : int, default=224
        Input image size used to compute the number of patches.
    patch_size : int, default=16
        Spatial patch size.
    in_chans : int, default=3
        Number of input channels.
    embed_dim : int, default=768
        Output embedding dimension.
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.num_patches = (
            (self.img_size[1] // self.patch_size[1]) *
            (self.img_size[0] // self.patch_size[0])
        )

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert an image-like tensor into patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            Patch tokens of shape (B, num_patches, embed_dim).
        """
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class AST(nn.Module):
    """Audio Spectrogram Transformer encoder.

    This encoder adapts a DeiT tiny distilled backbone to process audio spectrograms as
    3D patches. It returns a pseudo CLS token followed by the spectrogram patch tokens.

    Parameters
    ----------
    num_frames : int, default=32
        Number of temporal spectrogram frames consumed by each sample.
    modality : str, default="audio"
        Input modality name used to select the normalizer.
    **kwargs : Any
        Extra keyword arguments kept for compatibility with `encoder_builder`.
    """
    def __init__(
        self,
        num_frames: int = 32,
        modality: str = "audio",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.num_tokens = 253
        self.num_layers = 12
        self.output_dim = 192
        self.normalizer = get_normalizer(input_type=modality)

        self.v = timm.create_model("deit_tiny_distilled_patch16_224", pretrained=True)
        self.v.head = nn.Identity()
        self.v.head_dist = nn.Identity()

        self.v.patch_embed = PatchEmbed()
        original_embedding_dim = self.v.pos_embed.shape[2]
        self.v.patch_embed.num_patches = 252
        self.v.patch_embed.proj = nn.Conv3d(
            1,
            original_embedding_dim,
            kernel_size=(num_frames, 16, 16),
            stride=(1, 10, 10),
            bias=True,
        )
        self.v.pos_embed = nn.Parameter(
            torch.zeros(1, self.v.patch_embed.num_patches + 2, original_embedding_dim)
        )
        trunc_normal_(self.v.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode audio spectrograms into token features.

        Parameters
        ----------
        x : torch.Tensor
            Audio spectrogram tensor of shape (B, NUM_CLIPS, NUM_FRAMES, FREQ_BINS, S).

        Returns
        -------
        torch.Tensor
            Token features of shape (B, 1 + NUM_CLIPS * 252, output_dim).
        """
        x = self.normalizer(x)
        batch_size, num_clips, num_frames, freq_bins, spatial_size = x.size()
        num_sequences = batch_size * num_clips
        x = x.reshape(
            num_sequences,
            1,
            num_frames,
            freq_bins,
            spatial_size,
        )

        x = self.v.patch_embed(x)
        cls_tokens = self.v.cls_token.expand(num_sequences, -1, -1)
        dist_token = self.v.dist_token.expand(num_sequences, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)
        x = x + self.v.pos_embed
        x = self.v.pos_drop(x)
        for blk in self.v.blocks:
            x = blk(x)
        x = self.v.norm(x)

        cls_token = ((x[:, 0] + x[:, 1]) / 2).reshape(
            batch_size,
            num_clips,
            -1,
        )
        cls_token = cls_token.mean(dim=1, keepdim=True)
        patch_tokens = x[:, 2:, :].reshape(
            batch_size,
            num_clips * self.v.patch_embed.num_patches,
            -1,
        )

        return torch.cat((cls_token, patch_tokens), dim=1)
