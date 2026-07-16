from typing import Dict, Type

from torch.utils.data import Dataset

from data.datasets.audio import AudioDataset
from data.datasets.multimodal import (
    VideoFlowDataset,
    VideoAudioDataset,
    VideoObjectDetectionDataset,
    FlowAudioDataset,
    FlowObjectDetectionDataset,
    VideoFlowAudioDataset,
    VideoFlowObjectDetectionDataset,
)
from data.datasets.object_detection import ObjectDetectionDataset
from data.datasets.video import VideoDataset


dataset_builder: Dict[str, Type[Dataset]] = {
    "video": VideoDataset,
    "audio": AudioDataset,
    "flow": VideoDataset,
    "object-detection": ObjectDetectionDataset,
    "video_flow": VideoFlowDataset,
    "video_audio": VideoAudioDataset,
    "video_object-detection": VideoObjectDetectionDataset,
    "flow_audio": FlowAudioDataset,
    "flow_object-detection": FlowObjectDetectionDataset,
    "video_flow_audio": VideoFlowAudioDataset,
    "video_flow_object-detection": VideoFlowObjectDetectionDataset,
}
