"""Image preprocessing for the deepfake classifier.

Converts decoded RGB images into normalised, correctly-sized tensors
matching the training configuration (ImageNet statistics).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import settings

#: ImageNet channel means/stds used at training time.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_inference_transform(input_size: int = settings.input_size):
    """Return the eval-time transform applied to every model input."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size),
                          interpolation=transforms.InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


@dataclass(frozen=True)
class PreparedImage:
    """A resized image plus the tensor batch expected by the classifier."""

    image: Image.Image
    original_size: tuple[int, int]
    resized_size: tuple[int, int]


def prepare_image(image: Image.Image,
                  input_size: int = settings.input_size) -> PreparedImage:
    """Resize an RGB PIL image to the classifier's square input size."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    original = (image.width, image.height)
    resized = image.resize((input_size, input_size), Image.BILINEAR)
    return PreparedImage(
        image=resized,
        original_size=original,
        resized_size=(input_size, input_size),
    )


def images_to_tensor(images: list[Image.Image],
                     transform=None) -> torch.Tensor:
    """Stack transformed PIL images into a ``(N, 3, S, S)`` tensor."""
    if not images:
        raise ValueError("images_to_tensor requires at least one image.")
    transform = transform or build_inference_transform()
    return torch.stack([transform(img) for img in images])


def arrays_to_tensor(arrays: list[np.ndarray],
                     transform=None) -> torch.Tensor:
    """Stack uint8 RGB numpy frames into a normalised batch tensor."""
    pil_images = [Image.fromarray(a) for a in arrays]
    return images_to_tensor(pil_images, transform)
