"""
This file contains code adapted from an external repository:
multimodal-distillation
https://github.com/gorjanradevski/multimodal-distillation

Original authors: Gorjan Radevski, et al.
The code has been modified for this project to add:
- type annotations
- detailed docstrings
- project-specific refactoring
"""
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import torch
from torchvision.transforms import Compose

from data.utils.augmentations import (
    AudioAmplitudeToDB,
    AudioNormalizer,
    Normalizer,
    ToTensor,
    VideoCenterCrop,
    VideoNormalizer,
    VideoResize,
    augmentation_builder,
)


def clean_batch(batch: Dict[str, Any]) -> None:
    """Remove the duplicates of the batch "modalities" field.

    The input batch is modified in-place. The function keeps the first occurrence of 
    each modality name, preserving order.

    Parameters
    ----------
    batch : Dict[str, Any]
        Batch dictionary. Expected keys:
        - "modalities": a list-like of entries where each entry is indexable and its 
          first element is a modality identifier.
    """
    seen = set()
    modalities: List[Any] = []

    for mod_list in batch["modalities"]:
        mod = mod_list[0]
        if mod not in seen:
            seen.add(mod)
            modalities.append(mod)

    batch["modalities"] = modalities


def compile_transforms(transforms: Dict[str, Any]) -> Compose:
    """Compile a transform dictionary into a torchvision Compose.

    Parameters
    ----------
    transforms : Dict[str, Any]
        Dictionary of transforms. Values are transform callables.

    Returns
    -------
    torchvision.transforms.Compose
        A composed transform applying the provided transforms in insertion order.
    """
    return Compose(transforms.values())


def fix_bounding_box(box: List[int], video_size: Tuple[int, int]) -> List[int]:
    """Sanitize and clamp a bounding box to valid image coordinates.

    Parameters
    ----------
    box : List[int]
        Bounding box coordinates as [x1, y1, x2, y2].
    video_size : Tuple[int, int]
        Video size as (H, W).

    Returns
    -------
    List[int]
        Cleaned bounding box coordinates [x1, y1, x2, y2].
    """
    h, w = video_size

    # Cast to int and clamp non-negative
    x1, y1, x2, y2 = [max(0, int(b)) for b in box]

    # Ensure proper ordering
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    # Clamp to image bounds (max valid index is size-1)
    x1 = min(x1, w - 1)
    x2 = min(x2, w - 1)
    y1 = min(y1, h - 1)
    y2 = min(y2, h - 1)

    # Ensure non-zero width/height
    if x1 == x2:
        if x1 == 0:
            x2 = 1
        else:
            x1 -= 1

    if y1 == y2:
        if y1 == 0:
            y2 = 1
        else:
            y1 -= 1

    return [x1, y1, x2, y2]


def get_audio_segments(
    audio_frames: torch.Tensor,
    segment_length: int,
    audio_idxs: NDArray[np.int_],
) -> torch.Tensor:
    """Extract fixed-length audio segments centered at specific audio indices.

    For each `audio_index`, a segment of length `segment_length` is extracted centered 
    at that index. If the segment extends beyond the audio boundaries, zero-padding is 
    applied.

    Parameters
    ----------
    audio_frames : torch.Tensor
        Audio tensor of shape (C, N) where C is the number of channels/features and N is 
        the total number of audio frames/samples available.
    segment_length : int
        Length of each extracted segment.
    audio_idxs : np.ndarray
        Center indices around which segments are extracted.

    Returns
    -------
    torch.Tensor
        Concatenated segments of shape (len(audio_idxs) * C, segment_length). 
    """
    num_frames = audio_frames.shape[1]
    half_left = segment_length // 2
    half_right = segment_length - half_left  # ensures total = segment_length

    segments = []
    for center in audio_idxs:
        left = center - half_left
        right = center + half_right

        if left < 0 and right > num_frames:
            samples = torch.nn.functional.pad(
                audio_frames, pad=(abs(left), right - num_frames)
            )
        elif left < 0:
            samples = torch.nn.functional.pad(
                audio_frames, pad=(abs(left), 0)
            )[:, :segment_length]
        elif right > num_frames:
            samples = torch.nn.functional.pad(
                audio_frames, pad=(0, right - num_frames)
            )[:, -segment_length:]
        else:
            samples = audio_frames[:, left:right]

        segments.append(samples)

    return torch.cat(segments, dim=0)


def get_audio_transforms(
    augmentations_list: List[str],
    train: bool = False,
    existing_transforms: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the transform pipeline for audio inputs.

    During evaluation (`train=False`), a minimal inference pipeline is returned.
    During training, transforms are built from `augmentations_list` and always include
    "AudioAmplitudeToDB". If `existing_transforms` is provided, transforms with the same
    key are reused.

    Parameters
    ----------
    augmentations_list : List[str]
        List of augmentation names to apply during training.
    train : bool, default=False
        Whether to build the training pipeline.
    existing_transforms : dict[str, Any], optional
        Dictionary of already-instantiated transforms to reuse by name.

    Returns
    -------
    Dict[str, Any]
        Dictionary mapping transform names to transform objects.
    """
    # Testing pipeline (fixed)
    if not train:
        return {"AudioAmplitudeToDB": AudioAmplitudeToDB()}

    aug_list = deepcopy(augmentations_list)
    existing_transforms = existing_transforms or {}

    # During training, always add AudioAmplitudeToDB
    if "AudioAmplitudeToDB" not in aug_list:
        aug_list.append("AudioAmplitudeToDB")

    return {
        aug: augmentation_builder[aug](spatial_size=224, train=train)
        if aug not in existing_transforms
        else existing_transforms[aug]
        for aug in aug_list
    }


def get_normalizer(input_type: str) -> Normalizer:
    """Return the appropriate normalization transform for a given input type.

    Parameters
    ----------
    input_type : str
        Input type identifier. Supported values:
        - "audio"
        - "video"
        - "flow"

    Returns
    -------
    Normalizer
        Normalization transform instance.

    Raises
    ------
    ValueError
        If `input_type` is not recognized.
    """
    if input_type == "audio":
        return AudioNormalizer()
    if input_type in ("video", "flow"):
        return VideoNormalizer()

    raise ValueError(f"{input_type} not recognized!")


def get_video_transforms(
    augmentations_list: List[str],
    train: bool = False,
    existing_transforms: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the transform pipeline for video inputs.

    During evaluation (`train=False`), a fixed inference pipeline is returned.
    During training, transforms are built from `augmentations_list` and always
    include "ToTensor". If `existing_transforms` is provided, transforms with the same
    key are reused.

    Parameters
    ----------
    augmentations_list : List[str]
        List of augmentation names to apply during training.
    train : bool, default=False
        Whether to build the training pipeline.
    existing_transforms : dict[str, Any], optional
        Dictionary of already-instantiated transforms to reuse by name.

    Returns
    -------
    Dict[str, Any]
        Dictionary mapping transform names to transform objects.
    """
    # Testing pipeline (fixed)
    if not train:
        return {
            "VideoResize": VideoResize(spatial_size=224, train=False),
            "ToTensor": ToTensor(),
            "VideoCenterCrop": VideoCenterCrop(spatial_size=224),
        }

    aug_list = deepcopy(augmentations_list)
    existing_transforms = existing_transforms or {}
    
    # During training, always add ToTensor
    if "ToTensor" not in aug_list:
        aug_list.append("ToTensor")

    return {
        aug: augmentation_builder[aug](spatial_size=224, train=train, p=0.5)
        if aug not in existing_transforms
        else existing_transforms[aug]
        for aug in aug_list
    }


def video2audio_idxs(
    video_idxs: NDArray[np.int_],
    video_fps: int,
    audio_sample_rate: int,
) -> NDArray[np.int_]:
    """Convert video frame indices into corresponding audio sample indices.

    Parameters
    ----------
    video_idxs : np.ndarray
        Video frame indices.
    video_fps : int
        Video frames per second.
    audio_sample_rate : int
        Audio sample rate in Hz.

    Returns
    -------
    np.ndarray
        Audio sample indices corresponding to the provided video frame indices. The 
        returned array has the same shape as `video_idxs`.
    """
    scale = audio_sample_rate / video_fps
    return (video_idxs * scale).astype(np.int_)
