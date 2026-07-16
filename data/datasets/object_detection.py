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
from typing import Any, Dict, List, Tuple

import torch
from yacs.config import CfgNode

from data.datasets.base import BaseDataset
from data.utils.preparation import fix_bounding_box
from data.utils.samplers import Sampler, sampler_builder


class ObjectDetectionDataset(BaseDataset):
    """Dataset for loading object/hand detections aligned to sampled timesteps.

    This dataset expects precomputed detections stored inside the dataset metadata
    entries (e.g., JSON), under the key `"frames"`. Each element `sample["frames"][t]`
    should be a list of detection dicts with fields like:
    - x1, y1, x2, y2 : box coordinates (pixel-space)
    - category : string category (e.g., contains "hand" or not)
    - score : confidence score

    The output is padded to a fixed number of detections (`max_objects`) per timestep.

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

        self.cat2index: Dict[str, int] = {"pad": 0, "object": 1, "hand": 2}
        self.max_objects: int = 14

        # Force STLT sampler because for multimodal datasets `cfg.SAMPLER.NAME` can be 
        # general but ObjectDetectionDataset requires STLT sampler
        self.sampler: Sampler = sampler_builder["stlt"](
            cfg=cfg.SAMPLER, 
            train=self.train
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return one processed detection sample.

        The returned dict includes:
        - "object-detection": a dict of tensors:
            - "bboxes": (T, max_objects, 4)
            - "class_labels": (T, max_objects)
            - "scores": (T, max_objects)
            - "sides": (T, max_objects)
            - "states": (T, max_objects)
            - "src_key_padding_mask_boxes": (T, max_objects) boolean mask
        - "labels": action labels
        - "idxs": sampled frame indices
        - "modalities": list of modality tags
        - extra metadata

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

        # Initializes the parameters required by STLT
        bboxes_list: List[torch.Tensor] = []
        class_labels_list: List[torch.Tensor] = []
        scores_list: List[torch.Tensor] = []
        sides_list: List[torch.Tensor] = []
        states_list: List[torch.Tensor] = []
        pad_mask_list: List[torch.Tensor] = []

        # Decide indices: either externally provided (e.g., multimodal alignment),
        # or sampled from the video length.
        if self.idxs is None:
            idxs = self.sampler(video_length=len(sample["frames"]))
        else:
            idxs = self.idxs
            
        for i in idxs:
            boxes, class_labels, scores, sides, states = self._get_detections(sample, i)

            boxes, class_labels, scores, sides, states = self._pad_detections(
                boxes=boxes,
                class_labels=class_labels,
                scores=scores,
                sides=sides,
                states=states,
            )

            bboxes = torch.tensor(boxes, dtype=torch.float32)

            w, h = sample["size"]
            bboxes = bboxes / torch.tensor([w, h, w, h], dtype=torch.float32)

            cls = torch.tensor(class_labels)
            scr = torch.tensor(scores)
            sid = torch.tensor(sides)
            stt = torch.tensor(states)

            bboxes_list.append(bboxes)
            class_labels_list.append(cls)
            scores_list.append(scr)
            sides_list.append(sid)
            states_list.append(stt)
            pad_mask_list.append(cls == self.cat2index["pad"])

        return {
            self.dataset_type: {
                "bboxes": torch.stack(bboxes_list, dim=0),
                "class_labels": torch.stack(class_labels_list, dim=0),
                "scores": torch.stack(scores_list, dim=0),
                "sides": torch.stack(sides_list, dim=0),
                "states": torch.stack(states_list, dim=0),
                "src_key_padding_mask_boxes": torch.stack(pad_mask_list, dim=0),
            },
            "labels": self.get_actions(sample),
            "idxs": idxs,
            "modalities": [self.dataset_type],
        }

    def _get_detections(
        self,
        sample: Dict[str, Any],
        frame_idx: int,
    ) -> Tuple[List[List[int]], List[int], List[float], List[int], List[int]]:
        """Extract detections for one timestep from a sample.

        Parameters
        ----------
        sample : Dict[str, Any]
            Dataset entry containing `"frames"` and `"size"`.
        frame_idx : int
            Index into `sample["frames"]`.

        Returns
        -------
        Tuple[List[List[int]], List[int], List[float], List[int], List[int]]
            boxes, class_labels, scores, sides, states for this timestep.
        """
        w, h = sample["size"]
        frame_objects = sample["frames"][frame_idx]

        boxes: List[List[int]] = []
        class_labels: List[int] = []
        scores: List[float] = []

        for e in frame_objects:
            boxes.append(
                fix_bounding_box(
                    box=[e["x1"], e["y1"], e["x2"], e["y2"]], video_size=(h, w),
                )
            )
            class_labels.append(
                self.cat2index["hand"] if "hand" in e["category"] 
                else self.cat2index["object"]
            )
            scores.append(float(e["score"]))

        sides = [0] * len(class_labels)
        states = [0] * len(class_labels)

        return boxes, class_labels, scores, sides, states

    def _pad_detections(
        self,
        boxes: List[List[int]],
        class_labels: List[int],
        scores: List[float],
        sides: List[int],
        states: List[int],
    ) -> Tuple[List[List[int]], List[int], List[float], List[int], List[int]]:
        """Pad detections to `self.max_objects` entries.

        Parameters
        ----------
        boxes : List[List[int]]
            Bounding boxes as [x1, y1, x2, y2].
        class_labels : List[int]
            Class indices per box.
        scores : List[float]
            Detection scores per box.
        sides : List[int]
            Side metadata per box (kept for compatibility).
        states : List[int]
            State metadata per box (kept for compatibility).

        Returns
        -------
        Tuple[List[List[int]], List[int], List[float], List[int], List[int]]
            Padded versions of the inputs.
        """
        n = len(boxes)
        if n >= self.max_objects:
            return (
                boxes[: self.max_objects],
                class_labels[: self.max_objects],
                scores[: self.max_objects],
                sides[: self.max_objects],
                states[: self.max_objects],
            )

        pad_n = self.max_objects - n
        boxes = boxes + [[0, 0, 1e-9, 1e-9]] * pad_n
        class_labels = class_labels + [self.cat2index["pad"]] * pad_n
        scores = scores + [0.0] * pad_n
        sides = sides + [0] * pad_n
        states = states + [0] * pad_n

        return boxes, class_labels, scores, sides, states
