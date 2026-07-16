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
from collections import OrderedDict
from typing import Dict, Optional

import torch
from torch import nn


def generate_square_subsequent_mask(sz: int) -> torch.Tensor:
    """Generate a causal attention mask.

    Parameters
    ----------
    sz : int
        Number of tokens in the temporal sequence.

    Returns
    -------
    torch.Tensor
        Boolean mask of shape (sz, sz), where future positions are masked.
    """
    mask = ~(torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    return mask


class CategoryBoxEmbeddings(nn.Module):
    """Embed detection metadata for each bounding box.

    This module combines category, bounding box, confidence score, side, and state
    embeddings into one representation per detection.
    """
    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 768
        self.hidden_dropout_prob = 0.1
        self.layer_norm_eps = 0.1
        # [Padding, Object, Hand]
        self.category_embeddings = nn.Embedding(
            embedding_dim=self.hidden_size, num_embeddings=3, padding_idx=0
        )
        self.box_embedding = nn.Linear(4, self.hidden_size)
        self.score_embeddings = nn.Linear(1, self.hidden_size)
        # [Pad, Left, Right]
        self.side_embedding = nn.Embedding(
            num_embeddings=3, embedding_dim=self.hidden_size, padding_idx=0
        )
        # [Pad, No contact, Self contact, Another person, Portable obj., Stationary obj.]
        self.state_embedding = nn.Embedding(
            num_embeddings=6, embedding_dim=self.hidden_size, padding_idx=0
        )
        self.layer_norm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode object detection annotations.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Detection tensors with bounding boxes, labels, scores, sides, and states.

        Returns
        -------
        torch.Tensor
            Box embeddings of shape (B, NUM_FRAMES, NUM_BOXES, hidden_size).
        """
        category_embeddings = self.category_embeddings(batch["class_labels"])
        boxes_embeddings = self.box_embedding(batch["bboxes"])
        score_embeddings = self.score_embeddings(batch["scores"].unsqueeze(-1))
        sides_embedding = self.side_embedding(batch["sides"])
        states_embedding = self.state_embedding(batch["states"])
        embeddings = (
            category_embeddings
            + boxes_embeddings
            + score_embeddings
            + sides_embedding
            + states_embedding
        )
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings


class SpatialTransformer(nn.Module):
    """Per-frame transformer over object detections.

    Parameters
    ----------
    num_layers_spatial_transformer : int
        Number of Transformer encoder layers used within each frame.
    """
    def __init__(self, num_layers_spatial_transformer: int) -> None:
        super().__init__()
        self.hidden_size = 768
        self.hidden_dropout_prob = 0.1
        self.num_attention_heads = 8
        self.num_layers = num_layers_spatial_transformer

        self.category_box_embeddings = CategoryBoxEmbeddings()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=self.num_attention_heads,
            dim_feedforward=self.hidden_size * 4,
            dropout=self.hidden_dropout_prob,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=self.encoder_layer, num_layers=self.num_layers,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode detections independently for each frame.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Detection tensors for one batch.

        Returns
        -------
        torch.Tensor
            Per-frame layout embeddings of shape (B, NUM_FRAMES, hidden_size).
        """
        box_embeddings = self.category_box_embeddings(batch)
        batch_size, num_frames, num_boxes, hidden_size = box_embeddings.size()
        box_embeddings = torch.cat(
            (
                self.cls_token.expand(batch_size, num_frames, -1, -1),
                box_embeddings,
            ),
            dim=2,
        )
        src_key_padding_mask_boxes = torch.cat(
            (
                torch.zeros(
                    batch_size,
                    num_frames,
                    1,
                    dtype=torch.bool,
                    device=box_embeddings.device,
                ),
                batch["src_key_padding_mask_boxes"],
            ),
            dim=2,
        )
        box_embeddings = box_embeddings.flatten(0, 1)
        src_key_padding_mask_boxes = src_key_padding_mask_boxes.flatten(0, 1)
        box_embeddings = box_embeddings.transpose(0, 1)
        layout_embeddings = self.transformer(
            src=box_embeddings,
            src_key_padding_mask=src_key_padding_mask_boxes,
        )
        layout_embeddings = layout_embeddings.transpose(0, 1)
        layout_embeddings = layout_embeddings.view(
            batch_size,
            num_frames,
            num_boxes + 1,
            hidden_size,
        )
        layout_embeddings = layout_embeddings[:, :, 0, :]

        return layout_embeddings


class FramesEmbeddings(nn.Module):
    """Add temporal position embeddings to frame-level layout features.

    Parameters
    ----------
    num_frames : int
        Number of frames sampled from each video.
    num_layers_spatial_transformer : int
        Number of spatial Transformer layers used before temporal encoding.
    """
    def __init__(
        self,
        num_frames: int,
        num_layers_spatial_transformer: int,
    ) -> None:
        super().__init__()
        self.hidden_dropout_prob = 0.1
        self.layer_norm_eps = 0.1
        self.hidden_size = 768

        self.layout_embedding = SpatialTransformer(num_layers_spatial_transformer)
        self.position_embeddings = nn.Embedding(num_frames, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.hidden_size))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Create frame tokens with a CLS token.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Detection tensors for one batch.

        Returns
        -------
        torch.Tensor
            Temporal token sequence of shape (B, NUM_FRAMES + 1, hidden_size).
        """
        layout_embeddings = self.layout_embedding(batch)
        batch_size, num_frames, _ = layout_embeddings.size()
        position_embeddings = self.position_embeddings(
            torch.arange(num_frames, device=layout_embeddings.device).expand(1, -1)
        )
        embeddings = layout_embeddings + position_embeddings
        embeddings = self.dropout(self.layer_norm(embeddings))
        embeddings = torch.cat(
            (embeddings, self.cls_token.expand(batch_size, -1, -1)),
            dim=1,
        )
        return embeddings


class TemporalTransformer(nn.Module):
    """Temporal transformer over frame-level layout tokens.

    Parameters
    ----------
    num_frames : int
        Number of frames sampled from each video.
    num_layers_temporal_transformer : int
        Number of temporal Transformer encoder layers.
    num_layers_spatial_transformer : int
        Number of spatial Transformer encoder layers.
    """
    def __init__(
        self,
        num_frames: int,
        num_layers_temporal_transformer: int,
        num_layers_spatial_transformer: int,
    ) -> None:
        super().__init__()
        self.hidden_size = 768
        self.hidden_dropout_prob = 0.1
        self.num_attention_heads = 8
        self.num_layers = num_layers_temporal_transformer

        self.frames_embeddings = FramesEmbeddings(
            num_frames,
            num_layers_spatial_transformer,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=self.hidden_size,
                nhead=self.num_attention_heads,
                dim_feedforward=self.hidden_size * 4,
                dropout=self.hidden_dropout_prob,
                activation="gelu",
            ),
            num_layers=self.num_layers,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode temporal object-layout features.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Detection tensors for one batch.

        Returns
        -------
        torch.Tensor
            Token features of shape (B, NUM_FRAMES + 1, hidden_size).
        """
        embeddings = self.frames_embeddings(batch)
        embeddings = embeddings.transpose(0, 1)
        causal_mask = generate_square_subsequent_mask(embeddings.size(0)).to(
            embeddings.device
        )
        layout_embeddings = self.transformer(src=embeddings, mask=causal_mask)
        features = layout_embeddings[:-1, :, :]
        cls_token = layout_embeddings[-1, :, :]
        layout_embeddings = torch.cat(
            (cls_token.unsqueeze(1), features.permute(1, 0, 2)),
            dim=1,
        )
        layout_embeddings = layout_embeddings.contiguous()

        return layout_embeddings


class Stlt(nn.Module):
    """Spatio-temporal layout transformer encoder.

    Parameters
    ----------
    model_size : str, default="STLT-12"
        STLT model size. Supported values are "STLT-9" and "STLT-12".
    num_frames : int, default=16
        Number of frames sampled from each video.
    checkpoint_path : str, optional
        Path to a checkpoint used to initialize the encoder.
    modality : str, default="object-detection"
        Modality name kept for encoder-builder compatibility.
    """
    def __init__(
        self,
        num_frames: int = 16,
        modality: str = "object-detection",
        model_size: str = "STLT-12",
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._init_helpers()
        self.modality = modality
        self.num_tokens = num_frames + 1
        self.output_dim = 768
        num_layers_temporal_transformer = self.num_layers_temporal_transformer[model_size]
        num_layers_spatial_transformer = self.num_layers_spatial_transformer[model_size]
        self.backbone = TemporalTransformer(
            num_frames,
            num_layers_temporal_transformer,
            num_layers_spatial_transformer,
        )

        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            new_state_dict = OrderedDict()
            excluded_keys = {
                "backbone.frames_embeddings.layout_embedding."
                "category_box_embeddings.category_embeddings.weight",
                "backbone.frames_embeddings.position_embeddings.weight",
            }
            for k, v in checkpoint.items():
                if k not in excluded_keys:
                    new_state_dict[k] = v
            self.load_state_dict(new_state_dict, strict=False)

    def _init_helpers(self) -> None:
        """Initialize lookup tables for STLT model variants."""
        self.num_layers_temporal_transformer = {
            "STLT-9": 6,
            "STLT-12": 8,
        }
        self.num_layers_spatial_transformer = {
            "STLT-9": 3,
            "STLT-12": 4,
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode object detection sequences.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Detection tensors for one batch.

        Returns
        -------
        torch.Tensor
            Token features of shape (B, NUM_FRAMES + 1, output_dim).
        """
        features = self.backbone(batch)
        return features
