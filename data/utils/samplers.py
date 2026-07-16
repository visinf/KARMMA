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
from typing import Dict, Protocol, Type

import numpy as np
from numpy.typing import NDArray
from yacs.config import CfgNode


class Sampler(Protocol):
    """Protocol for sampler callables used across the project."""

    def __call__(self, video_length: int) -> NDArray[np.int_]:
        """Return sampled frame indices for a video."""


class GeneralSampler:
    """General-purpose frame sampler.

    This sampler supports two modes:
    1) Uniform sampling over the entire video (FRAME_UNIFORM=True).
    2) Multi-clip sampling with stride-based frame spacing (FRAME_UNIFORM=False).

    Parameters
    ----------
    cfg : CfgNode
        Configuration object defining sampling behavior.
    train : bool, default=False
        Whether the sampler is used in training mode.
    """
    def __init__(self, cfg: CfgNode, train: bool = False) -> None:
        self.cfg = cfg
        self.train = train
        self.num_frames: int = cfg.NUM_FRAMES
        self.stride: int = cfg.STRIDE
        self.num_clips: int = cfg.NUM_CLIPS
        self.frame_uniform: bool = cfg.FRAME_UNIFORM

    def __call__(self, video_length: int) -> NDArray[np.int_]:
        """Sample frame indices from a video.

        If `frame_uniform=True`, the video is divided into `num_frames * num_clips`
        temporal segments and one index is sampled per segment.

        Otherwise, `num_clips` clip offsets are selected and `num_frames` indices are
        sampled per clip, spaced by `stride`. Out-of-bound indices are handled by
        repeating the last valid index within each clip.

        Parameters
        ----------
        video_length : int
            Total number of frames in the video.

        Returns
        -------
        np.ndarray
            Sampled frame indices of shape (num_frames * num_clips,).
        """
        if self.frame_uniform:
            frame_idxs = self._sample_uniform_frames(video_length)
        else:
            clip_offsets = self._get_clip_offsets(video_length)
            frame_idxs = (
                clip_offsets[:, None]
                + np.arange(self.num_frames)[None, :] * self.stride
            ).reshape(-1, self.num_frames)

            # repeat last valid frame for out-of-bound indices
            safe = frame_idxs < video_length
            last = np.max(np.where(safe, frame_idxs, -1), axis=1)
            frame_idxs = np.concatenate(np.where(safe, frame_idxs, last[:, None]))

        return frame_idxs.astype(int)

    def _sample_uniform_frames(self, video_length: int) -> NDArray[np.int_]:
        """Divide a video into uniform segments and sample one frame per segment.

        The video is divided into `num_frames * num_clips` temporal segments.
        During training, a random frame is selected within each segment.
        During evaluation, the center frame of each segment is selected.

        Parameters
        ----------
        video_length : int
            Total number of frames in the video.

        Returns
        -------
        np.ndarray
            Array of sampled frame indices of shape (num_frames * num_clips,).
        """
        total_len = self.num_frames * self.num_clips

        # segment boundaries (rounded like the original loop)
        seg_size = float(video_length - 1) / total_len
        starts = np.round(seg_size * np.arange(total_len)).astype(int)
        ends = np.round(seg_size * (np.arange(total_len) + 1)).astype(int)

        if self.train:
            frame_idxs = np.random.randint(starts, ends + 1)
        else:
            frame_idxs = (starts + ends) // 2

        return frame_idxs.astype(int)

    def _get_clip_offsets(self, video_length: int) -> NDArray[np.int_]:
        """Choose clip offsets for a video.

        Offsets determine the starting frame index for each sampled clip.

        Training mode:
        - Computes an average interval and randomly shifts offsets within each interval.
        - Falls back to random offsets or zeros depending on the video length.

        Evaluation mode:
        - Computes an average interval and selects centered offsets (shifted by avg/2).
        - Falls back to zeros if the video is too short.

        Parameters
        ----------
        video_length : int
            Total number of frames in the video.

        Returns
        -------
        np.ndarray
            Clip offsets of shape (num_clips,).
        """
        original_num_frames = self.num_frames * self.stride

        if self.train:
            avg_interval = (video_length - original_num_frames + 1) // self.num_clips

            if avg_interval > 0:
                base_offsets = np.arange(self.num_clips) * avg_interval
                clip_offsets = base_offsets + np.random.randint(
                    avg_interval, size=self.num_clips
                )
            elif video_length > max(self.num_clips, original_num_frames):
                clip_offsets = np.sort(
                    np.random.randint(
                        video_length - original_num_frames + 1,
                        size=self.num_clips,
                    )
                )
            elif avg_interval == 0:
                ratio = (video_length - original_num_frames + 1.0) / self.num_clips
                clip_offsets = np.around(np.arange(self.num_clips) * ratio).astype(int)
            else:
                clip_offsets = np.zeros((self.num_clips,), dtype=int)
        else:
            avg_interval = (video_length - original_num_frames + 1) / float(self.num_clips)

            if video_length > original_num_frames - 1:
                base_offsets = np.arange(self.num_clips) * avg_interval
                clip_offsets = (base_offsets + avg_interval / 2.0).astype(int)
            else:
                clip_offsets = np.zeros((self.num_clips,), dtype=int)

        return clip_offsets


class StltSampler:
    """Segment-based temporal sampler (STLT-style).

    This sampler divides a video into `num_frames` temporal segments and samples one frame
    per segment.

    Parameters
    ----------
    cfg : CfgNode
        Configuration object defining sampling behavior.
    train : bool, default=False
        Whether the sampler is used in training mode.
    """
    def __init__(self, cfg: CfgNode, train: bool = False) -> None:
        self.cfg = cfg
        self.train = train
        self.num_frames: int = cfg.NUM_FRAMES

    def __call__(self, video_length: int) -> NDArray[np.int_]:
        """Sample frame indices from a video.

        The video is divided into `num_frames` temporal segments.
        During training, a random frame is selected within each segment.
        During evaluation, the center frame of each segment is selected.

        Parameters
        ----------
        video_length : int
            Total number of frames in the video.

        Returns
        -------
        np.ndarray
            Sampled frame indices of shape (num_frames,).
        """
        seg_size = float(video_length - 1) / self.num_frames
        starts = np.round(seg_size * np.arange(self.num_frames)).astype(int)
        ends = np.round(seg_size * (np.arange(self.num_frames) + 1)).astype(int)

        if self.train:
            frame_idxs = np.random.randint(starts, ends + 1)
        else:
            frame_idxs = (starts + ends) // 2

        return frame_idxs.astype(int)


sampler_builder: Dict[str, Type[Sampler]] = {
    "general": GeneralSampler,
    "stlt": StltSampler,
}
