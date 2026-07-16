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
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray
import torch
import torchaudio.functional as AF
import torchaudio.transforms as AT
from yacs.config import CfgNode

from data.datasets.base import BaseDataset
from data.utils.preparation import (
    compile_transforms,
    get_audio_segments,
    get_audio_transforms,
    video2audio_idxs,
)


class AudioDataset(BaseDataset):
    """Dataset for loading audio and computing spectrogram-based features. This dataset 
    reads raw audio samples from an HDF5 resource, extracts temporal segments aligned to
    video frame indices, and converts them into mel spectrograms.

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

        self.spectrogram = AT.MelSpectrogram(
            n_fft=1024,
            win_length=160,
            hop_length=80,
            center=True,
            pad_mode="reflect",
            power=2.0,
        )
        self.enforced_transforms: Optional[Dict[str, Any]] = None
        self.open_resource()
        
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed audio sample. The returned dict includes:
        - "audio": spectrogram tensor
        - "labels": action labels
        - "idxs": sampled video-frame indices used to align audio segments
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
        audio_transforms = get_audio_transforms(
            augmentations_list=self.cfg.AUGMENTATIONS.AUDIO,
            train=self.train,
            existing_transforms=existing_transforms,
        )
        self.enforced_transforms = audio_transforms
        audio_transforms = compile_transforms(audio_transforms)

        # Decide indices: either externally provided (e.g., multimodal alignment),
        # or sampled from the video length.
        if self.idxs is None:
            idxs = self.sampler(video_length=self.get_video_length(sample))
        else:
            idxs = self.idxs

        # Create the mel spectrograms and apply transforms
        spectrograms = self._get_audio_spectrograms(
            idxs=idxs,
            video_id=sample["id"],
            start_timestamp=sample["start_timestamp"],
            stop_timestamp=sample["stop_timestamp"],
        ).unsqueeze(0)
        spectrograms = audio_transforms(spectrograms)

        return {
            self.dataset_type: spectrograms,
            "labels": self.get_actions(sample),
            "idxs": idxs,
            "modalities": [self.dataset_type],
        }

    def _get_audio_spectrograms(
        self,
        idxs: NDArray[np.int_],
        video_id: str,
        start_timestamp: str,
        stop_timestamp: str,
    ) -> torch.Tensor:
        """Extract mel spectrograms aligned to the provided video frame indices.

        Parameters
        ----------
        idxs : np.ndarray
            Indices selected by the sampler.
        video_id : str
            Video identifier used as key in the audio HDF5 file.
        start_timestamp : str
            Start timestamp in the format "%H:%M:%S.%f".
        stop_timestamp : str
            Stop timestamp in the format "%H:%M:%S.%f".

        Returns
        -------
        torch.Tensor
            Mel spectrogram tensor computed from concatenated audio segments.
        """
        audio_sample_rate = self.cfg.AUDIO_SAMPLE_RATE

        frame_offset = int(
            self._timestamp_delta_seconds(
                stop_timestamp=start_timestamp
            ) * audio_sample_rate
        )
        num_samples = int(
            self._timestamp_delta_seconds(
                stop_timestamp=stop_timestamp, 
                start_timestamp=start_timestamp
            ) * audio_sample_rate
        )

        audio = torch.tensor(
            self.resource[video_id][frame_offset : frame_offset + num_samples]
        ).unsqueeze(0)

        new_audio_sample_rate = self.cfg.AUDIO_RESAMPLE_RATE or audio_sample_rate
        if new_audio_sample_rate != audio_sample_rate:
            audio = AF.resample(audio, audio_sample_rate, new_audio_sample_rate)
            audio_sample_rate = new_audio_sample_rate

        audio_idxs = video2audio_idxs(
            video_idxs=idxs,
            video_fps=self.cfg.VIDEO_FPS,
            audio_sample_rate=audio_sample_rate,
        )

        segment_length = int(self.cfg.AUDIO_SEGMENT_LENGTH * audio_sample_rate)
        audio_segments = get_audio_segments(
            audio_frames=audio,
            segment_length=segment_length,
            audio_idxs=audio_idxs,
        )

        return self.spectrogram(audio_segments)

    def _timestamp_delta_seconds(
        self,
        stop_timestamp: str,
        start_timestamp: Optional[str] = None,
    ) -> float:
        """Compute time difference in seconds between two timestamps. If 
        `start_timestamp` is None, it is assumed to be "00:00:00.00".

        Parameters
        ----------
        stop_timestamp : str
            Stop timestamp in the format "%H:%M:%S.%f".
        start_timestamp : str, optional
            Start timestamp in the format "%H:%M:%S.%f".

        Returns
        -------
        float
            Time difference in seconds (stop - start).
        """
        stop_dt = datetime.strptime(stop_timestamp, "%H:%M:%S.%f")
        start_dt = datetime.strptime(start_timestamp or "00:00:00.00", "%H:%M:%S.%f")
        return (stop_dt - start_dt).total_seconds()
