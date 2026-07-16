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
import random
from typing import Any, Dict, Protocol, Type, Union

from PIL.Image import Image
import torch
import torchaudio.transforms as AT
from torchaudio.transforms import AmplitudeToDB
from torchvision.transforms import ColorJitter, Normalize, RandomCrop, Resize
from torchvision.transforms import functional as TF


class AudioAmplitudeToDB:
    """Convert amplitude to decibel scale.
    
    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        self.amplitude_to_db = AmplitudeToDB()

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply amplitude-to-dB conversion.

        Parameters
        ----------
        audio : torch.Tensor
            Input audio tensor.

        Returns
        -------
        torch.Tensor
            Output audio tensor in decibel scale.
        """
        return self.amplitude_to_db(audio)


class AudioFrequencyMasking:
    """Apply torchaudio frequency masking stochastically during training.
    
    Parameters
    ----------
    p : float, default=0.5
        Probability of applying the transform.
    freq_mask_param : int, default=80
        Maximum possible length of the frequency mask.
    train : bool, default=False
        If False, the transform becomes a no-op.
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(
        self,
        p: float = 0.5,
        freq_mask_param: int = 80,
        train: bool = False,
        **kwargs: Any,
    ) -> None:
        self.p = p
        self.transform = (
            AT.FrequencyMasking(freq_mask_param=freq_mask_param, iid_masks=True)
            if train
            else IdentityTransform()
        )

    def __call__(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """Apply frequency masking with probability `p`.

        Parameters
        ----------
        spectrogram : torch.Tensor
            Input spectrogram tensor.

        Returns
        -------
        torch.Tensor
            Masked or original tensor.
        """
        return (
            self.transform(spectrogram) if random.uniform(0, 1) < self.p 
            else spectrogram
        )


class AudioNormalizer:
    """Normalize audio features using fixed mean and std.
    
    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        self.mean = -28.1125
        self.std = 16.5627

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Normalize audio tensor.

        Parameters
        ----------
        audio : torch.Tensor
            Input audio tensor.

        Returns
        -------
        torch.Tensor
            Normalized audio tensor.
        """
        return (audio - self.mean) / self.std


class AudioTimeMasking:
    """Apply torchaudio time masking stochastically during training.
    
    Parameters
    ----------
    p : float, default=0.5
        Probability of applying the transform.
    time_mask_param : int, default=80
        Maximum possible length of the time mask.
    train : bool, default=False
        If False, the transform becomes a no-op.
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(
        self,
        p: float = 0.5,
        time_mask_param: int = 80,
        train: bool = False,
        **kwargs: Any,
    ) -> None:
        self.p = p
        self.transform = (
            AT.TimeMasking(time_mask_param=time_mask_param, iid_masks=True)
            if train
            else IdentityTransform()
        )

    def __call__(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """Apply time masking with probability `p`.

        Parameters
        ----------
        spectrogram : torch.Tensor
            Input spectrogram tensor.

        Returns
        -------
        torch.Tensor
            Masked or original tensor.
        """
        return (
            self.transform(spectrogram) if random.uniform(0, 1) < self.p 
            else spectrogram
        )


class IdentityTransform:
    """Identity transform that returns the input unchanged. This is used as a no-op 
    placeholder for conditional transforms.
    
    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        pass

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the input unchanged.

        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            The same input tensor.
        """
        return tensor


class Normalizer(Protocol):
    """Protocol for normalizers used across the project."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return a normalized tensor."""


class VideoCenterCrop:
    """Center crop.

    Parameters
    ----------
    spatial_size : int
        Crop size (square).
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, spatial_size: int, **kwargs: Any) -> None:
        self.spatial_size = spatial_size

    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        """Apply center cropping.

        Parameters
        ----------
        frame : torch.Tensor
            Frame tensor of shape (C, H, W).

        Returns
        -------
        torch.Tensor
            Cropped tensor of shape (C, spatial_size, spatial_size).
        """
        return TF.center_crop(frame, self.spatial_size)


class VideoColorJitter:
    """Apply a deterministic ColorJitter sampled at construction time for ensuring 
    temporal consistency.

    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        (
            self.fn_idxs,
            self.brightness_factor,
            self.contrast_factor,
            self.saturation_factor,
            self.hue_factor,
        ) = ColorJitter.get_params(
            brightness=(0.75, 1.25),
            contrast=(0.75, 1.25),
            saturation=(0.75, 1.25),
            hue=(-0.1, 0.1),
        )

    def __call__(self, frame: Image) -> Image:
        """Apply color jitter to an image.

        Parameters
        ----------
        frame : PIL.Image.Image
            Input frame.

        Returns
        -------
        PIL.Image.Image
            Jittered frame.
        """
        for fn_id in self.fn_idxs:
            if fn_id == 0 and self.brightness_factor is not None:
                frame = TF.adjust_brightness(frame, self.brightness_factor)
            elif fn_id == 1 and self.contrast_factor is not None:
                frame = TF.adjust_contrast(frame, self.contrast_factor)
            elif fn_id == 2 and self.saturation_factor is not None:
                frame = TF.adjust_saturation(frame, self.saturation_factor)
            elif fn_id == 3 and self.hue_factor is not None:
                frame = TF.adjust_hue(frame, self.hue_factor)

        return frame


class VideoNormalizer:
    """Normalize RGB video frames using ImageNet statistics.
    
    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        self.normalize = Normalize(
            mean=(0.4850, 0.4560, 0.4060),
            std=(0.2290, 0.2240, 0.2250),
        )

    def __call__(self, frame: torch.Tensor) -> torch.Tensor:
        """Normalize a frame tensor.

        Parameters
        ----------
        frame : torch.Tensor
            Frame tensor of shape (C, H, W).

        Returns
        -------
        torch.Tensor
            Normalized tensor.
        """
        return self.normalize(frame)


class VideoRandomCrop:
    """Random crop sampled once per instance for temporal consistency.

    Parameters
    ----------
    spatial_size : int
        Target crop size (square).
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, spatial_size: int, **kwargs: Any) -> None:
        self.spatial_size = (spatial_size, spatial_size)

    def __call__(self, frame: Image) -> Image:
        """Crop a frame using parameters sampled on first call.

        Parameters
        ----------
        frame : PIL.Image.Image
            Input frame.

        Returns
        -------
        PIL.Image.Image
            Cropped frame.
        """
        if (
            not hasattr(self, "top")
            and not hasattr(self, "left")
            and not hasattr(self, "height")
            and not hasattr(self, "width")
        ):
            self.top, self.left, self.height, self.width = RandomCrop.get_params(
                frame, self.spatial_size
            )

        return TF.crop(frame, self.top, self.left, self.height, self.width)


class VideoRandomHorizontalFlip:
    """Random horizontal flip with probability `p`, sampled once per instance.

    Parameters
    ----------
    p : float, default=0.5
        Flip probability.
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, p: float = 0.5, **kwargs: Any) -> None:
        self.flip = torch.rand(1) < p

    def __call__(self, frame: Union[Image, torch.Tensor]) -> Union[Image, torch.Tensor]:
        """Flip the input if the sampled decision is True.

        Parameters
        ----------
        frame : PIL.Image.Image or torch.Tensor
            Input frame.

        Returns
        -------
        PIL.Image.Image or torch.Tensor
            Flipped or original frame.
        """
        return TF.hflip(frame) if self.flip else frame


class VideoResize:
    """Resize frames to a fixed size (or random scale during training).
    
    Parameters
    ----------
    spatial_size : int
        Base spatial size for resizing.
    train : bool, default=False
        If True, samples a larger resize size for scale augmentation.
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, spatial_size: int, train: bool = False, **kwargs: Any) -> None:
        frame_size = (
            int(spatial_size * random.uniform(1.15, 1.43)) if train else spatial_size
        )
        self.resize = Resize(frame_size, antialias=True)

    def __call__(self, frame: Image) -> Image:
        """Resize a frame.

        Parameters
        ----------
        frame : PIL.Image.Image
            Input frame.

        Returns
        -------
        PIL.Image.Image
            Resized frame.
        """
        return self.resize(frame)


class ToTensor:
    """Convert a PIL image to a torch tensor.
    
    Parameters
    ----------
    **kwargs : Any
        Unused. Present for compatibility with builder-style construction.
    """
    def __init__(self, **kwargs: Any) -> None:
        pass

    def __call__(self, frame: Image) -> torch.Tensor:
        """Convert input frame to tensor.

        Parameters
        ----------
        frame : PIL.Image.Image
            Input frame.

        Returns
        -------
        torch.Tensor
            Tensor image.
        """
        return TF.to_tensor(frame)


augmentation_builder: Dict[str, Type[Any]] = {
    "AudioAmplitudeToDB": AudioAmplitudeToDB,
    "AudioFrequencyMasking": AudioFrequencyMasking,
    "AudioNormalizer": AudioNormalizer,
    "AudioTimeMasking": AudioTimeMasking,
    "IdentityTransform": IdentityTransform,
    "VideoCenterCrop": VideoCenterCrop,
    "VideoColorJitter": VideoColorJitter,
    "VideoNormalizer": VideoNormalizer,
    "VideoRandomCrop": VideoRandomCrop,
    "VideoRandomHorizontalFlip": VideoRandomHorizontalFlip,
    "VideoResize": VideoResize,
    "ToTensor": ToTensor,
}
