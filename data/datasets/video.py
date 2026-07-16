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
import io
from typing import Any, Dict, List, Optional

import numpy as np
from numpy.typing import NDArray
from PIL import Image
import torch
from yacs.config import CfgNode

from data.datasets.base import BaseDataset
from data.utils.preparation import compile_transforms, get_video_transforms


class VideoDataset(BaseDataset):
    """Dataset for loading RGB frames or optical flow frames from HDF5 resources.

    Parameters
    ----------
    cfg : CfgNode
        Configuration object defining dataset behavior.
    train : bool, default=False
        Whether to use the training split.
    test : bool, default=False
        Whether to use the test split. If True, forces `train=False`.
    """
    def __init__(self, cfg: CfgNode, train: bool = False, test: bool = False) -> None:
        super().__init__(cfg=cfg, train=train, test=test)

        self.enforced_transforms: Optional[Dict[str, Any]] = None
        self.open_resource()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed sample. The returned dict includes:
        - modality tensor under key `self.dataset_type` ("video" or "flow")
        - "labels": action labels
        - "idxs": sampled indices used to fetch frames
        - "modalities": list of modality tags

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        Dict[str, Any]
            Sample dictionary ready for model input.
        """
        sample = self.dataset[idx]

        # Existing transforms can be enforced by wrapper datasets to keep
        # consistent spatial/temporal augmentation across modalities.
        existing_transforms = self.existing_transforms or {}
        video_transforms = get_video_transforms(
            augmentations_list=self.cfg.AUGMENTATIONS.get(self.dataset_type.upper()),
            train=self.train,
            existing_transforms=existing_transforms,
        )
        self.enforced_transforms = video_transforms
        video_transforms = compile_transforms(video_transforms)

        # Decide indices: either externally provided (e.g., multimodal alignment),
        # or sampled from the video length.
        if self.idxs is None:
            idxs = self.sampler(video_length=self.get_video_length(sample))
        else:
            idxs = self.idxs

        # Decode frames for the required modality and apply transforms frame-by-frame
        narration_id = sample["narration_id"] if self.dataset_name == "EK100" else -1

        frames = self._get_frames(
            idxs=idxs,
            video_id=sample["id"],
            narration_id=narration_id,
        )
        frames = [video_transforms(frame) for frame in frames]
        frames = torch.stack(frames, dim=0)

        # If we have 3-crop inference, move crops to the front:
        # (T, 3, C, H, W) -> (3, T, C, H, W)
        if frames.ndim > 4:
            frames = frames.permute(1, 0, 2, 3, 4)

        spatial_size = frames.size(-1)

        # Combine crops/clips into the leading dimension and keep NUM_FRAMES as the
        # temporal axis.
        frames = frames.reshape(
            -1,
            self.cfg.SAMPLER.NUM_FRAMES,
            3,
            spatial_size,
            spatial_size,
        )

        return {
            self.dataset_type: frames,
            "labels": self.get_actions(sample),
            "idxs": idxs,
            "modalities": [self.dataset_type],
        }

    def _get_frames(
        self,
        idxs: NDArray[np.int_],
        video_id: str,
        narration_id: int,
    ) -> List[Image.Image]:
        """Get frames based on dataset type.

        Parameters
        ----------
        idxs : np.ndarray
            Sampled indices.
        video_id : str
            Video identifier used as key in the HDF5 file.
        narration_id : int
            Narration identifier for EK100. Ignored for SSv2.

        Returns
        -------
        List[PIL.Image.Image]
            List of decoded frames.
        """
        return (
            self._get_video_frames(
                idxs=idxs,
                video_id=video_id,
                narration_id=narration_id
            ) if self.dataset_type == "video"
            else self._get_flow_frames(
                idxs=idxs,
                video_id=video_id,
                narration_id=narration_id
            )
        )

    def _get_video_frames(
        self,
        idxs: NDArray[np.int_],
        video_id: str,
        narration_id: int,
    ) -> List[Image.Image]:
        """Load RGB frames for a given sample.

        Parameters
        ----------
        idxs : np.ndarray
            Video frame indices.
        video_id : str
            Video identifier used as key in the HDF5 file.
        narration_id : int
            Narration identifier for EK100. Ignored for SSv2.

        Returns
        -------
        List[PIL.Image.Image]
            RGB frames as PIL images.
        """
        return self._decode_frames_from_resource(
            idxs=idxs,
            video_id=video_id,
            narration_id=narration_id
        )

    def _get_flow_frames(
        self,
        idxs: NDArray[np.int_],
        video_id: str,
        narration_id: int,
    ) -> List[Image.Image]:
        """Load optical flow frames for a given sample.

        For EK100, flow is stored as separate U and V frames. This method fetches
        both and merges them into a 3-channel RGB-like image where:
        - R: U component
        - G: V component
        - B: zeros

        For SSv2, flow is stored directly as 3-channel frames.

        Parameters
        ----------
        idxs : np.ndarray
            Base flow indices (one per timestep).
        video_id : str
            Video identifier used as key in the HDF5 file.
        narration_id : int
            Narration identifier for EK100. Ignored for SSv2.

        Returns
        -------
        List[PIL.Image.Image]
            Flow frames encoded as 3-channel PIL images.
        """
        if self.dataset_name == "EK100":
            idxs_u = 2 * idxs
            idxs_v = idxs_u + 1

            # Interleave U and V indices: [u0, v0, u1, v1, ...]
            interleaved = np.empty((idxs_u.size + idxs_v.size,), dtype=idxs_u.dtype)
            interleaved[0::2] = idxs_u
            interleaved[1::2] = idxs_v

            frames_uv = self._decode_frames_from_resource(
                idxs=interleaved, video_id=video_id, narration_id=narration_id
            )
            frames_u = frames_uv[0::2]
            frames_v = frames_uv[1::2]

            return [
                Image.merge("RGB", [fu, fv, Image.new("L", size=fv.size)])
                for fu, fv in zip(frames_u, frames_v)
            ]

        # SSv2: flow stored directly as frames
        return self._decode_frames_from_resource(
            idxs=idxs, video_id=video_id, narration_id=narration_id
        )

    def _decode_frames_from_resource(
        self,
        idxs: NDArray[np.int_],
        video_id: str,
        narration_id: int,
    ) -> List[Image.Image]:
        """Decode frames (stored as encoded image bytes) from the underlying HDF5
        resource. This method deduplicates indices to avoid repeated reads and then
        restores the original index order.

        Parameters
        ----------
        idxs : np.ndarray
            Indices to fetch from the resource.
        video_id : str
            Video identifier used as key in the HDF5 file.
        narration_id : int
            Narration identifier for EK100. Ignored for SSv2.

        Returns
        -------
        List[PIL.Image.Image]
            Decoded frames in the same order as `idxs`.
        """
        unique_idxs, inv_idxs = np.unique(idxs, return_inverse=True)

        if self.dataset_name == "EK100":
            frames = self.resource[video_id][narration_id][unique_idxs]
        else:
            frames = self.resource[video_id][unique_idxs]

        frames = [Image.open(io.BytesIO(frames[i])) for i in range(len(unique_idxs))]
        return [frames[i] for i in inv_idxs]
