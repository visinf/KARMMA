from collections import OrderedDict
from functools import lru_cache, reduce
from math import ceil
from operator import mul
from typing import List, Optional, Tuple, Type, Union

from einops import rearrange
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch import nn
from timm.models.layers import DropPath, trunc_normal_
from torchvision.transforms import functional as TF

from data.utils.preparation import get_normalizer


def window_partition(
    x: torch.Tensor,
    window_size: Tuple[int, int, int],
) -> torch.Tensor:
    """Partition a 5D feature map into non-overlapping 3D windows.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (B, D, H, W, C).
    window_size : Tuple[int, int, int]
        Temporal, height, and width dimensions of each window.

    Returns
    -------
    torch.Tensor
        Window tensor of shape (B * num_windows, prod(window_size), C).
    """
    batch_size, depth, height, width, channels = x.shape
    x = x.view(
        batch_size,
        depth // window_size[0],
        window_size[0],
        height // window_size[1],
        window_size[1],
        width // window_size[2],
        window_size[2],
        channels,
    )
    windows = (
        x.permute(0, 1, 3, 5, 2, 4, 6, 7)
        .contiguous()
        .view(-1, reduce(mul, window_size), channels)
    )
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: Tuple[int, int, int],
    batch_size: int,
    depth: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Reverse `window_partition`.

    Parameters
    ----------
    windows : torch.Tensor
        Window tensor of shape (B * num_windows, prod(window_size), C).
    window_size : Tuple[int, int, int]
        Temporal, height, and width dimensions of each window.
    batch_size : int
        Batch size.
    depth : int
        Temporal depth of the output feature map.
    height : int
        Height of the output feature map.
    width : int
        Width of the output feature map.

    Returns
    -------
    torch.Tensor
        Restored feature map of shape (B, D, H, W, C).
    """
    x = windows.view(
        batch_size,
        depth // window_size[0],
        height // window_size[1],
        width // window_size[2],
        window_size[0],
        window_size[1],
        window_size[2],
        -1,
    )
    x = (
        x.permute(0, 1, 4, 2, 5, 3, 6, 7)
        .contiguous()
        .view(batch_size, depth, height, width, -1)
    )
    return x


def get_window_size(
    x_size: Tuple[int, int, int],
    window_size: Tuple[int, int, int],
    shift_size: Optional[Tuple[int, int, int]] = None,
) -> Union[Tuple[int, int, int], Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """Adjust window and shift sizes to fit the input resolution.

    Parameters
    ----------
    x_size : Tuple[int, int, int]
        Input temporal, height, and width dimensions.
    window_size : Tuple[int, int, int]
        Requested window size.
    shift_size : Tuple[int, int, int], optional
        Requested cyclic shift size.

    Returns
    -------
    Tuple[int, int, int] or Tuple[Tuple[int, int, int], Tuple[int, int, int]]
        Adjusted window size. If `shift_size` is provided, the adjusted shift size is
        returned as well.
    """
    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


@lru_cache()
def compute_mask(
    depth: int,
    height: int,
    width: int,
    window_size: Tuple[int, int, int],
    shift_size: Tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    """Compute the attention mask used by shifted windows.

    Parameters
    ----------
    depth : int
        Temporal depth after padding.
    height : int
        Height after padding.
    width : int
        Width after padding.
    window_size : Tuple[int, int, int]
        Window size used for partitioning.
    shift_size : Tuple[int, int, int]
        Cyclic shift size.
    device : torch.device
        Device on which the mask should be allocated.

    Returns
    -------
    torch.Tensor
        Attention mask of shape (num_windows, prod(window_size), prod(window_size)).
    """
    img_mask = torch.zeros((1, depth, height, width, 1), device=device)
    cnt = 0
    for d in (
        slice(-window_size[0]),
        slice(-window_size[0], -shift_size[0]),
        slice(-shift_size[0], None),
    ):
        for h in (
            slice(-window_size[1]),
            slice(-window_size[1], -shift_size[1]),
            slice(-shift_size[1], None),
        ):
            for w in (
                slice(-window_size[2]),
                slice(-window_size[2], -shift_size[2]),
                slice(-shift_size[2], None),
            ):
                img_mask[:, d, h, w, :] = cnt
                cnt += 1
    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(
        attn_mask != 0,
        float(-100.0),
    ).masked_fill(attn_mask == 0, float(0.0))
    return attn_mask


class Mlp(nn.Module):
    """Multilayer perceptron used inside Swin blocks.

    Parameters
    ----------
    in_features : int
        Size of the input feature dimension.
    hidden_features : int, optional
        Size of the hidden feature dimension. If `None`, `in_features` is used.
    out_features : int, optional
        Size of the output feature dimension. If `None`, `in_features` is used.
    act_layer : Type[nn.Module], default=nn.GELU
        Activation layer class.
    drop : float, default=0.0
        Dropout probability.
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Output tensor with the same leading dimensions as `x`.
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class WindowAttention3D(nn.Module):
    """Window-based multi-head self-attention with relative position bias.

    Parameters
    ----------
    dim : int
        Number of input channels.
    window_size : Tuple[int, int, int]
        Temporal, height, and width dimensions of the attention window.
    num_heads : int
        Number of attention heads.
    qkv_bias : bool, default=False
        Whether to add a learnable bias to query, key, and value projections.
    qk_scale : float, optional
        Scale override for query-key attention.
    attn_drop : float, default=0.0
        Attention dropout probability.
    proj_drop : float, default=0.0
        Output projection dropout probability.
    """
    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int, int],
        num_heads: int,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(torch.zeros(
            (2 * window_size[0] - 1)
            * (2 * window_size[1] - 1)
            * (2 * window_size[2] - 1),
            num_heads,
        ))

        # get pair-wise relative position index for each token inside the window
        coords_d = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply window attention.

        Parameters
        ----------
        x : torch.Tensor
            Input features of shape (num_windows * B, N, C).
        mask : torch.Tensor, optional
            Attention mask of shape (num_windows, N, N).

        Returns
        -------
        torch.Tensor
            Attended features of shape (num_windows * B, N, C).
        """
        batch_windows, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_windows,
            num_tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index[:num_tokens, :num_tokens].reshape(-1)
        ].reshape(num_tokens, num_tokens, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            num_windows = mask.shape[0]
            attn = (
                attn.view(
                    batch_windows // num_windows,
                    num_windows,
                    self.num_heads,
                    num_tokens,
                    num_tokens,
                )
                + mask.unsqueeze(1).unsqueeze(0)
            )
            attn = attn.view(-1, self.num_heads, num_tokens, num_tokens)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(
            batch_windows,
            num_tokens,
            channels,
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock3D(nn.Module):
    """Swin Transformer block with optional shifted-window attention.

    Parameters
    ----------
    dim : int
        Number of input channels.
    num_heads : int
        Number of attention heads.
    window_size : Tuple[int, int, int], default=(2, 7, 7)
        Temporal, height, and width dimensions of each attention window.
    shift_size : Tuple[int, int, int], default=(0, 0, 0)
        Cyclic shift size for shifted-window attention.
    mlp_ratio : float, default=4.0
        Ratio between hidden MLP dimension and input dimension.
    qkv_bias : bool, default=True
        Whether to add a learnable bias to query, key, and value projections.
    qk_scale : float, optional
        Scale override for query-key attention.
    drop : float, default=0.0
        Dropout probability.
    attn_drop : float, default=0.0
        Attention dropout probability.
    drop_path : float, default=0.0
        Stochastic depth probability.
    act_layer : Type[nn.Module], default=nn.GELU
        Activation layer class.
    norm_layer : Type[nn.Module], default=nn.LayerNorm
        Normalization layer class.
    use_checkpoint : bool, default=False
        Whether to use activation checkpointing.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: Tuple[int, int, int] = (2, 7, 7),
        shift_size: Tuple[int, int, int] = (0, 0, 0),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Type[nn.Module] = nn.GELU,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.use_checkpoint = use_checkpoint

        assert 0 <= self.shift_size[0] < self.window_size[0], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[1] < self.window_size[1], "shift_size must in 0-window_size"
        assert 0 <= self.shift_size[2] < self.window_size[2], "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention3D(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward_part1(
        self,
        x: torch.Tensor,
        mask_matrix: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply shifted-window attention.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, D, H, W, C).
        mask_matrix : torch.Tensor, optional
            Attention mask for shifted windows.

        Returns
        -------
        torch.Tensor
            Attention output of shape (B, D, H, W, C).
        """
        batch_size, depth, height, width, channels = x.shape
        window_size, shift_size = get_window_size(
            (depth, height, width),
            self.window_size,
            self.shift_size,
        )

        x = self.norm1(x)
        # pad feature maps to multiples of window size
        pad_l = pad_t = pad_d0 = 0
        pad_d1 = (window_size[0] - depth % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - height % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - width % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b, pad_d0, pad_d1))
        _, padded_depth, padded_height, padded_width, _ = x.shape
        # cyclic shift
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(
                x,
                shifts=(-shift_size[0], -shift_size[1], -shift_size[2]),
                dims=(1, 2, 3),
            )
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        # partition windows
        x_windows = window_partition(shifted_x, window_size)
        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)
        # merge windows
        attn_windows = attn_windows.view(-1, *(window_size + (channels,)))
        shifted_x = window_reverse(
            attn_windows,
            window_size,
            batch_size,
            padded_depth,
            padded_height,
            padded_width,
        )
        # reverse cyclic shift
        if any(i > 0 for i in shift_size):
            x = torch.roll(
                shifted_x,
                shifts=(shift_size[0], shift_size[1], shift_size[2]),
                dims=(1, 2, 3),
            )
        else:
            x = shifted_x

        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :depth, :height, :width, :].contiguous()
        return x

    def forward_part2(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block MLP.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, D, H, W, C).

        Returns
        -------
        torch.Tensor
            MLP output of shape (B, D, H, W, C).
        """
        return self.drop_path(self.mlp(self.norm2(x)))

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor) -> torch.Tensor:
        """Apply the Swin block.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, D, H, W, C).
        mask_matrix : torch.Tensor
            Attention mask for cyclic shift.

        Returns
        -------
        torch.Tensor
            Output feature map of shape (B, D, H, W, C).
        """

        shortcut = x
        if self.use_checkpoint:
            x = checkpoint.checkpoint(self.forward_part1, x, mask_matrix)
        else:
            x = self.forward_part1(x, mask_matrix)
        x = shortcut + self.drop_path(x)

        if self.use_checkpoint:
            x = x + checkpoint.checkpoint(self.forward_part2, x)
        else:
            x = x + self.forward_part2(x)

        return x


class PatchMerging(nn.Module):
    """Patch merging layer.

    Parameters
    ----------
    dim : int
        Number of input channels.
    norm_layer : Type[nn.Module], default=nn.LayerNorm
        Normalization layer class.
    """
    def __init__(
        self,
        dim: int,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample spatial dimensions and expand channels.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, D, H, W, C).

        Returns
        -------
        torch.Tensor
            Downsampled feature map of shape (B, D, ceil(H / 2), ceil(W / 2), 2 * C).
        """
        _, _, height, width, _ = x.shape

        # padding
        pad_input = (height % 2 == 1) or (width % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, width % 2, 0, height % 2))

        x0 = x[:, :, 0::2, 0::2, :]
        x1 = x[:, :, 1::2, 0::2, :]
        x2 = x[:, :, 0::2, 1::2, :]
        x3 = x[:, :, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)

        x = self.norm(x)
        x = self.reduction(x)

        return x


class BasicLayer(nn.Module):
    """Swin Transformer stage.

    Parameters
    ----------
    dim : int
        Number of feature channels.
    depth : int
        Number of Swin blocks in this stage.
    num_heads : int
        Number of attention heads.
    window_size : Tuple[int, int, int], default=(1, 7, 7)
        Local attention window size.
    mlp_ratio : float, default=4.0
        Ratio between hidden MLP dimension and input dimension.
    qkv_bias : bool, default=False
        Whether to add a learnable bias to query, key, and value projections.
    qk_scale : float, optional
        Scale override for query-key attention.
    drop : float, default=0.0
        Dropout probability.
    attn_drop : float, default=0.0
        Attention dropout probability.
    drop_path : float or List[float], default=0.0
        Stochastic depth probability for this stage.
    norm_layer : Type[nn.Module], default=nn.LayerNorm
        Normalization layer class.
    downsample : Type[nn.Module], optional
        Downsampling layer at the end of the stage.
    use_checkpoint : bool, default=False
        Whether to use activation checkpointing inside Swin blocks.
    """
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: Tuple[int, int, int] = (1, 7, 7),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: Union[float, List[float]] = 0.0,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        downsample: Optional[Type[nn.Module]] = None,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(0, 0, 0) if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                use_checkpoint=use_checkpoint,
            )
            for i in range(depth)])

        self.downsample = downsample
        if self.downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the Swin stage.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map of shape (B, C, D, H, W).

        Returns
        -------
        torch.Tensor
            Output feature map of shape (B, C, D, H, W), with spatial downsampling
            applied if configured.
        """
        batch_size, _, depth, height, width = x.shape
        window_size, shift_size = get_window_size(
            (depth, height, width),
            self.window_size,
            self.shift_size,
        )
        x = rearrange(x, 'b c d h w -> b d h w c')
        padded_depth = int(np.ceil(depth / window_size[0])) * window_size[0]
        padded_height = int(np.ceil(height / window_size[1])) * window_size[1]
        padded_width = int(np.ceil(width / window_size[2])) * window_size[2]
        attn_mask = compute_mask(
            padded_depth,
            padded_height,
            padded_width,
            window_size,
            shift_size,
            x.device,
        )
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = x.view(batch_size, depth, height, width, -1)

        if self.downsample is not None:
            x = self.downsample(x)
        x = rearrange(x, 'b d h w c -> b c d h w')
        return x


class PatchEmbed3D(nn.Module):
    """Video-to-patch embedding layer.

    Parameters
    ----------
    patch_size : Tuple[int, int, int], default=(2, 4, 4)
        Temporal, height, and width dimensions of each patch.
    in_chans : int, default=3
        Number of input channels.
    embed_dim : int, default=96
        Output embedding dimension.
    norm_layer : Type[nn.Module], optional
        Optional normalization layer class applied after projection.
    """
    def __init__(
        self,
        patch_size: Tuple[int, int, int] = (2, 4, 4),
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer: Optional[Type[nn.Module]] = None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project videos into patch tokens.

        Parameters
        ----------
        x : torch.Tensor
            Video tensor of shape (B, C, D, H, W).

        Returns
        -------
        torch.Tensor
            Patch feature map of shape (B, embed_dim, D', H', W').
        """
        _, _, depth, height, width = x.size()
        if width % self.patch_size[2] != 0:
            x = F.pad(x, (0, self.patch_size[2] - width % self.patch_size[2]))
        if height % self.patch_size[1] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - height % self.patch_size[1]))
        if depth % self.patch_size[0] != 0:
            x = F.pad(
                x,
                (0, 0, 0, 0, 0, self.patch_size[0] - depth % self.patch_size[0]),
            )

        x = self.proj(x)
        if self.norm is not None:
            depth, height, width = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(
                -1,
                self.embed_dim,
                depth,
                height,
                width,
            )

        return x


class SwinTransformer3D(nn.Module):
    """Swin Transformer 3D backbone.

    This is a PyTorch implementation of the Swin Transformer backbone adapted to
    spatio-temporal inputs.

    Parameters
    ----------
    pretrained : str, optional
        Path to a 2D Swin checkpoint used for inflation.
    pretrained2d : bool, default=True
        Whether the checkpoint is a 2D model that should be inflated to 3D.
    patch_size : Tuple[int, int, int], default=(4, 4, 4)
        Temporal, height, and width dimensions of each patch.
    in_chans : int, default=3
        Number of input channels.
    embed_dim : int, default=96
        Base embedding dimension.
    depths : List[int], default=[2, 2, 6, 2]
        Number of Swin blocks in each stage.
    num_heads : List[int], default=[3, 6, 12, 24]
        Number of attention heads in each stage.
    window_size : Tuple[int, int, int], default=(2, 7, 7)
        Local attention window size.
    mlp_ratio : float, default=4.0
        Ratio between hidden MLP dimension and input dimension.
    qkv_bias : bool, default=True
        Whether to add a learnable bias to query, key, and value projections.
    qk_scale : float, optional
        Scale override for query-key attention.
    drop_rate : float, default=0.0
        Dropout probability.
    attn_drop_rate : float, default=0.0
        Attention dropout probability.
    drop_path_rate : float, default=0.2
        Stochastic depth probability.
    norm_layer : Type[nn.Module], default=nn.LayerNorm
        Normalization layer class.
    patch_norm : bool, default=False
        Whether to add normalization after patch embedding.
    frozen_stages : int, default=-1
        Number of early stages to freeze. A value of -1 keeps all stages trainable.
    use_checkpoint : bool, default=False
        Whether to use activation checkpointing inside Swin stages.
    """
    def __init__(
        self,
        pretrained: Optional[str] = None,
        pretrained2d: bool = True,
        patch_size: Tuple[int, int, int] = (4, 4, 4),
        in_chans: int = 3,
        embed_dim: int = 96,
        depths: List[int] = [2, 2, 6, 2],
        num_heads: List[int] = [3, 6, 12, 24],
        window_size: Tuple[int, int, int] = (2, 7, 7),
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.2,
        norm_layer: Type[nn.Module] = nn.LayerNorm,
        patch_norm: bool = False,
        frozen_stages: int = -1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()

        self.pretrained = pretrained
        self.pretrained2d = pretrained2d
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.frozen_stages = frozen_stages
        self.window_size = window_size
        self.patch_size = patch_size

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2**i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if i_layer < self.num_layers - 1 else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        self.num_features = int(embed_dim * 2**(self.num_layers-1))

        # add a norm layer for each output
        self.norm = norm_layer(self.num_features)

        self._freeze_stages()

    def _freeze_stages(self) -> None:
        """Freeze the configured early stages in evaluation mode."""
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 1:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages):
                m = self.layers[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def inflate_weights(self) -> None:
        """Inflate 2D Swin checkpoint weights into the 3D backbone.

        The extra temporal axis is initialized by repeating and scaling compatible 2D
        parameters. Relative position bias tables are interpolated when needed.
        """
        checkpoint = torch.load(self.pretrained, map_location='cpu')
        state_dict = checkpoint['model']

        # delete relative_position_index since we always re-init it
        relative_position_index_keys = [
            k for k in state_dict.keys()
            if "relative_position_index" in k
        ]
        for k in relative_position_index_keys:
            del state_dict[k]

        # delete attn_mask since we always re-init it
        attn_mask_keys = [k for k in state_dict.keys() if "attn_mask" in k]
        for k in attn_mask_keys:
            del state_dict[k]

        state_dict['patch_embed.proj.weight'] = (
            state_dict['patch_embed.proj.weight']
            .unsqueeze(2)
            .repeat(1, 1, self.patch_size[0], 1, 1)
            / self.patch_size[0]
        )

        # bicubic interpolate relative_position_bias_table if not match
        relative_position_bias_table_keys = [
            k for k in state_dict.keys()
            if "relative_position_bias_table" in k
        ]
        for k in relative_position_bias_table_keys:
            relative_position_bias_table_pretrained = state_dict[k]
            relative_position_bias_table_current = self.state_dict()[k]
            L1, nH1 = relative_position_bias_table_pretrained.size()
            L2, nH2 = relative_position_bias_table_current.size()
            L2 = (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
            wd = self.window_size[0]
            if nH1 != nH2:
                print(f"Error in loading {k}, passing")
            else:
                if L1 != L2:
                    S1 = int(L1 ** 0.5)
                    relative_position_bias_table_pretrained_resized = F.interpolate(
                        relative_position_bias_table_pretrained.permute(1, 0).view(1, nH1, S1, S1),
                        size=(2 * self.window_size[1] - 1, 2 * self.window_size[2] - 1),
                        mode='bicubic',
                    )
                    relative_position_bias_table_pretrained = (
                        relative_position_bias_table_pretrained_resized
                        .view(nH2, L2)
                        .permute(1, 0)
                    )
            state_dict[k] = relative_position_bias_table_pretrained.repeat(2 * wd - 1, 1)

        self.load_state_dict(state_dict, strict=False)
        print(f"=> loaded successfully '{self.pretrained}'")
        del checkpoint
        torch.cuda.empty_cache()

    def init_weights(self, pretrained: Optional[str] = None) -> None:
        """Initialize the weights in backbone.

        Parameters
        ----------
        pretrained : str, optional
            Path to pretrained weights.
        """
        def _init_weights(m):
            """Initialize a module in-place."""
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        if pretrained:
            self.pretrained = pretrained
        if isinstance(self.pretrained, str):
            self.apply(_init_weights)
            print(f'load model from: {self.pretrained}')

            if self.pretrained2d:
                # Inflate 2D model into 3D model.
                self.inflate_weights()
            else:
                raise ValueError("Functionality not available!")

        elif self.pretrained is None:
            self.apply(_init_weights)
        else:
            raise TypeError('pretrained must be a str or None')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a video tensor.

        Parameters
        ----------
        x : torch.Tensor
            Video tensor of shape (B, C, D, H, W).

        Returns
        -------
        torch.Tensor
            Feature map of shape (B, C', D', H', W').
        """
        x = self.patch_embed(x)

        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x.contiguous())

        x = rearrange(x, 'n c d h w -> n d h w c')
        x = self.norm(x)
        x = rearrange(x, 'n d h w c -> n c d h w')

        return x

    def train(self, mode: bool = True) -> None:
        """Set training mode while keeping frozen stages in evaluation mode.

        Parameters
        ----------
        mode : bool, default=True
            Whether to enable training mode.
        """
        super(SwinTransformer3D, self).train(mode)
        self._freeze_stages()


class Swin(nn.Module):
    """Swin encoder wrapper used by KARMMA.

    This wrapper normalizes video or audio-shaped inputs, runs the 3D Swin backbone,
    and returns token features with a pseudo CLS token prepended.

    Parameters
    ----------
    num_frames : int, default=32
        Number of frames per clip.
    modality : str, default="video"
        Input modality name used to select normalization and audio handling.
    model_size : str, default="Swin-B"
        Swin model size. Supported values are "Swin-T" and "Swin-B".
    checkpoint_path : str, optional
        Path to a checkpoint used to initialize the Swin backbone.
    """
    def __init__(
        self,
        num_frames: int = 32,
        modality: str = "video",
        model_size: str = "Swin-B",
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.num_tokens = ceil(num_frames / 2) * 49 + 1
        (
            self.num_layers,
            self.output_dim,
            embed_dim,
            depths,
            num_heads,
            drop_path_rate
        ) = (
            12, 768, 96, [2, 2, 6, 2], [3, 6, 12, 24], 0.1
        ) if model_size == "Swin-T" else (
            24, 1024, 128, [2, 2, 18, 2], [4, 8, 16, 32], 0.2
        )
        self.normalizer = get_normalizer(input_type=modality)

        self.spatial_size = 224

        # Create backbone
        self.backbone = SwinTransformer3D(
            patch_size=(2, 4, 4),
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=(8, 7, 7),
            mlp_ratio=4.0,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=drop_path_rate,
            patch_norm=True,
        )

        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            new_state_dict = OrderedDict()
            for k, v in checkpoint["state_dict"].items():
                if "backbone" in k:
                    name = k[9:]
                    new_state_dict[name] = v
            self.backbone.load_state_dict(new_state_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode video or audio clips into token features.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor. Video and flow inputs are expected as
            (B, NUM_CLIPS, NUM_FRAMES, C, S, S). Audio inputs are expected as
            (B, NUM_CLIPS, NUM_FRAMES, H, W) and are converted to three channels.

        Returns
        -------
        torch.Tensor
            Token features of shape (B, num_tokens, output_dim).
        """
        if self.modality == "audio":
            batch_size, num_clips, num_frames, height, width = x.size()
            x = x.reshape(batch_size * num_clips, num_frames, height, width)
            x = F.interpolate(x, size=(224, 224)).reshape(
                batch_size,
                num_clips,
                num_frames,
                1,
                224,
                224,
            )
            x = x.repeat(1, 1, 1, 3, 1, 1)

        x = self.normalizer(x)
        batch_size, num_clips, num_frames, channels, _, spatial_size = x.size()
        x = x.reshape(
            batch_size * num_clips,
            num_frames,
            channels,
            spatial_size,
            spatial_size,
        )
        if spatial_size != self.spatial_size:
            x = x.view(-1, channels, spatial_size, spatial_size)
            x = TF.resize(x, size=(self.spatial_size, self.spatial_size), antialias=True)
            x = x.view(
                batch_size * num_clips,
                num_frames,
                channels,
                self.spatial_size,
                self.spatial_size,
            )

        x = x.permute(0, 2, 1, 3, 4)
        features = self.backbone(x)
        features = features.reshape(batch_size, self.output_dim, -1).transpose(2, 1)
        pseudo_cls_token = features.mean(dim=1).unsqueeze(1)
        features = torch.cat((pseudo_cls_token, features), dim=1)
        return features
