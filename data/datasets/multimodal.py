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
from typing import Any, Dict

from torch.utils.data import Dataset
from yacs.config import CfgNode

from data.datasets.audio import AudioDataset
from data.datasets.object_detection import ObjectDetectionDataset
from data.datasets.video import VideoDataset


def _update_dataset_type(cfg: CfgNode, dataset_type: str) -> CfgNode:
    """Clone a config and override `DATASET_TYPE`.

    Parameters
    ----------
    cfg : CfgNode
        Dataset configuration.
    dataset_type : str
        Dataset type to set in the cloned config ("video", "audio", "flow", 
        "object-detection").

    Returns
    -------
    CfgNode
        A cloned config with `DATASET_TYPE` set.
    """
    mod_cfg = cfg.clone()
    mod_cfg.defrost()
    mod_cfg.DATASET_TYPE = dataset_type
    mod_cfg.freeze()
    return mod_cfg


def _merge_samples(all_data: Dict[str, Any], data: Dict[str, Any]) -> None:
    """Merge a modality sample into the aggregate dict in-place.

    Parameters
    ----------
    all_data : Dict[str, Any]
        Aggregate output dict (modified in-place).
    data : Dict[str, Any]
        New sample dict to merge into `all_data`.
    """
    for key, value in data.items():
        if key == "modalities":
            all_data[key] += value
        else:
            all_data[key] = value


class VideoFlowDataset(Dataset):
    """Dataset combining RGB video and optical flow. This wrapper ensures temporal 
    alignment by sampling indices from the flow dataset and reusing them for video.
    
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
        self.video_dataset = VideoDataset(
            _update_dataset_type(cfg, "video"), train=train, test=test
        )
        self.flow_dataset = VideoDataset(
            _update_dataset_type(cfg, "flow"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to optical flow).
        """
        return len(self.flow_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed RGB video and optical flow sample. The returned 
        dict includes:
        - "video": RGB video frames
        - "flow": Optical flow frames
        - "labels": action labels
        - "idxs": sampled optical flow indices used to align video frames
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
        flow_data = self.flow_dataset[idx]
        
        self.video_dataset.set_idxs(flow_data["idxs"])
        self.video_dataset.set_transforms(self.flow_dataset.enforced_transforms)
        video_data = self.video_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, video_data)
        _merge_samples(all_data, flow_data)
        return all_data


class VideoAudioDataset(Dataset):
    """Dataset combining RGB video and audio. This wrapper ensures temporal 
    alignment by sampling indices from the audio dataset and reusing them for video.
    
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
        self.video_dataset = VideoDataset(
            _update_dataset_type(cfg, "video"), train=train, test=test
        )
        self.audio_dataset = AudioDataset(
            _update_dataset_type(cfg, "audio"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to audio).
        """
        return len(self.audio_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed RGB video and audio sample. The returned dict 
        includes:
        - "video": RGB video frames
        - "audio": Audio spectrograms
        - "labels": action labels
        - "idxs": sampled audio indices used to align video frames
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
        audio_data = self.audio_dataset[idx]
        
        self.video_dataset.set_idxs(audio_data["idxs"])
        video_data = self.video_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, video_data)
        _merge_samples(all_data, audio_data)
        return all_data


class VideoObjectDetectionDataset(Dataset):
    """Dataset combining RGB video and object detection. This wrapper ensures temporal 
    alignment by sampling indices from the video dataset and reusing them for object 
    detection.
    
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
        self.video_dataset = VideoDataset(
            _update_dataset_type(cfg, "video"), train=train, test=test
        )
        self.object_detection_dataset = ObjectDetectionDataset(
            _update_dataset_type(cfg, "object-detection"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to video).
        """
        return len(self.video_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed RGB video and object detection sample. The 
        returned dict includes:
        - "video": RGB video frames
        - "object-detection": Object detection annotations
        - "labels": action labels
        - "idxs": sampled video indices used to align object detection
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
        video_data = self.video_dataset[idx]
        
        self.object_detection_dataset.set_idxs(video_data["idxs"])
        object_detection_data = self.object_detection_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, video_data)
        _merge_samples(all_data, object_detection_data)
        return all_data


class FlowAudioDataset(Dataset):
    """Dataset combining optical flow and audio. This wrapper ensures temporal alignment
    by sampling indices from the audio dataset and reusing them for optical flow.
    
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
        self.flow_dataset = VideoDataset(
            _update_dataset_type(cfg, "flow"), train=train, test=test
        )
        self.audio_dataset = AudioDataset(
            _update_dataset_type(cfg, "audio"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to audio).
        """
        return len(self.audio_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed optical flow and audio sample. The returned 
        dict includes:
        - "flow": Optical flow frames
        - "audio": Audio spectrograms
        - "labels": action labels
        - "idxs": sampled audio indices used to align optical flow frames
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
        audio_data = self.audio_dataset[idx]
        
        self.flow_dataset.set_idxs(audio_data["idxs"])
        flow_data = self.flow_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, flow_data)
        _merge_samples(all_data, audio_data)
        return all_data


class FlowObjectDetectionDataset(Dataset):
    """Dataset combining optical flow and object detection. This wrapper ensures 
    temporal alignment by sampling indices from the flow dataset and reusing them for 
    object detection.
    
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
        self.flow_dataset = VideoDataset(
            _update_dataset_type(cfg, "flow"), train=train, test=test
        )
        self.object_detection_dataset = ObjectDetectionDataset(
            _update_dataset_type(cfg, "object-detection"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to optical flow).
        """
        return len(self.flow_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed optical flow and object detection sample. The 
        returned dict includes:
        - "flow": Optical flow frames
        - "object-detection": Object detection annotations
        - "labels": action labels
        - "idxs": sampled optical flow indices used to align object detection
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
        flow_data = self.flow_dataset[idx]
        
        self.object_detection_dataset.set_idxs(flow_data["idxs"])
        object_detection_data = self.object_detection_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, flow_data)
        _merge_samples(all_data, object_detection_data)
        return all_data


class VideoFlowAudioDataset(Dataset):
    """Dataset combining RGB video, optical flow, and audio. This wrapper ensures 
    temporal alignment by sampling indices from the audio dataset and reusing them for 
    optical flow and video.
    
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
        self.video_dataset = VideoDataset(
            _update_dataset_type(cfg, "video"), train=train, test=test
        )
        self.flow_dataset = VideoDataset(
            _update_dataset_type(cfg, "flow"), train=train, test=test
        )
        self.audio_dataset = AudioDataset(
            _update_dataset_type(cfg, "audio"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to audio).
        """
        return len(self.audio_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed RGB video, optical flow, and audio sample. The 
        returned dict includes:
        - "video": RGB video frames
        - "flow": Optical flow frames
        - "audio": Audio spectrograms
        - "labels": action labels
        - "idxs": sampled audio indices used to align video and flow frames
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
        audio_data = self.audio_dataset[idx]
        
        self.flow_dataset.set_idxs(audio_data["idxs"])
        flow_data = self.flow_dataset[idx]
        
        self.video_dataset.set_idxs(audio_data["idxs"])
        self.video_dataset.set_transforms(self.flow_dataset.enforced_transforms)
        video_data = self.video_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, video_data)
        _merge_samples(all_data, flow_data)
        _merge_samples(all_data, audio_data)
        return all_data


class VideoFlowObjectDetectionDataset(Dataset):
    """Dataset combining RGB video, optical flow, and object detection. This wrapper 
    ensures temporal alignment by sampling indices from the flow dataset and reusing 
    them for video and object detection.
    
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
        self.video_dataset = VideoDataset(
            _update_dataset_type(cfg, "video"), train=train, test=test
        )
        self.flow_dataset = VideoDataset(
            _update_dataset_type(cfg, "flow"), train=train, test=test
        )
        self.object_detection_dataset = ObjectDetectionDataset(
            _update_dataset_type(cfg, "object-detection"), train=train, test=test
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns
        -------
        int
            Number of dataset entries (anchored to optical flow).
        """
        return len(self.flow_dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed RGB video, optical flow, and object detection 
        sample. The returned dict includes:
        - "video": RGB video frames
        - "flow": Optical flow frames
        - "object-detection": Object detection annotations
        - "labels": action labels
        - "idxs": sampled optical flow indices used to align video and object detection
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
        flow_data = self.flow_dataset[idx]
        
        self.video_dataset.set_idxs(flow_data["idxs"])
        self.video_dataset.set_transforms(self.flow_dataset.enforced_transforms)
        video_data = self.video_dataset[idx]
        
        self.object_detection_dataset.set_idxs(flow_data["idxs"])
        object_detection_data = self.object_detection_dataset[idx]

        all_data: Dict[str, Any] = {"modalities": []}
        _merge_samples(all_data, video_data)
        _merge_samples(all_data, flow_data)
        _merge_samples(all_data, object_detection_data)
        return all_data
