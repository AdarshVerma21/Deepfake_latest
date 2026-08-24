"""Deepfake image classifier architectures.

Provides a compact but faithful Xception implementation - the
architecture popularised by the FaceForensics++ benchmark - and thin
wrappers around torchvision CNN backbones. All variants share one
interface used by the inference pipeline and by Grad-CAM:

* ``forward(x) -> logits``
* ``gradcam_layer`` - the final convolutional feature block
* ``head`` / ``feature_extractor`` separation for fine-tuning
"""

from __future__ import annotations

import logging
from typing import Dict, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _depthwise_separable(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    """Xception-style depthwise-separable convolution (dw + pw, both + BN)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1,
                  groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
    )


class SeparableBlock(nn.Module):
    """Two depthwise-separable convolutions with ReLU between them."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int,
                 stride: int = 1, apply_relu: bool = True) -> None:
        super().__init__()
        layers = [_depthwise_separable(in_ch, mid_ch)]
        if apply_relu:
            layers.append(nn.ReLU(inplace=True))
        layers.append(_depthwise_separable(mid_ch, out_ch, stride=stride))
        self.block = nn.Sequential(*layers)
        self.relu_after = apply_relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x)) if self.relu_after else self.block(x)


class EntryExitFlowBlock(nn.Module):
    """Downsampling residual block used by Xception entry/exit flows."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = SeparableBlock(in_ch, in_ch, out_ch, stride=2)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class MiddleFlowBlock(nn.Module):
    """Identity residual block from the Xception middle flow."""

    def __init__(self, channels: int = 728) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _depthwise_separable(channels, channels),
            nn.ReLU(inplace=True),
            _depthwise_separable(channels, channels),
            nn.ReLU(inplace=True),
            _depthwise_separable(channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class XceptionFeatures(nn.Module):
    """Convolutional trunk of the Xception deepfake detector.

    Output feature map: ``(B, 2048, H/32, W/32)`` for a 224px input.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.entry1 = EntryExitFlowBlock(64, 128)
        self.entry2 = EntryExitFlowBlock(128, 256)
        self.entry3 = EntryExitFlowBlock(256, 728)
        self.middleflow = nn.Sequential(*(MiddleFlowBlock(728) for _ in range(8)))
        self.exit1 = EntryExitFlowBlock(728, 1024)
        self.exit2 = SeparableBlock(1024, 2048, 2048)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.entry1(x)
        x = self.entry2(x)
        x = self.entry3(x)
        x = self.middleflow(x)
        x = self.exit1(x)
        return self.exit2(x)


class DeepfakeNet(nn.Module):
    """Unified two-class deepfake classifier.

    Wraps a convolutional feature extractor plus a small classification
    head so every supported backbone shares one inference interface.
    """

    #: Human-readable description surfaced in the UI / reports.
    architecture_name: str = "unknown"

    def __init__(self, feature_extractor: nn.Module, feature_dim: int,
                 num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, num_classes),
        )

    @property
    def gradcam_layer(self) -> nn.Module:
        """Final conv block whose activations feed Grad-CAM."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        pooled = self.pool(features).flatten(1)
        return self.head(pooled)


class XceptionDeepfakeNet(DeepfakeNet):
    """Xception variant as commonly used for FaceForensics++ detection."""

    architecture_name = "Xception"

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__(XceptionFeatures(), feature_dim=2048,
                         num_classes=num_classes)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.feature_extractor.exit2


class EfficientNetDeepfakeNet(DeepfakeNet):
    """EfficientNet-B0 transfer-learning wrapper."""

    architecture_name = "EfficientNet-B0"

    def __init__(self, num_classes: int = 2,
                 pretrained: bool = False) -> None:
        import torchvision

        weights = (
            torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        net = torchvision.models.efficientnet_b0(weights=weights)
        super().__init__(net.features, feature_dim=1280, num_classes=num_classes)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.feature_extractor[-1]


class ResNetDeepfakeNet(DeepfakeNet):
    """ResNet-50 transfer-learning wrapper."""

    architecture_name = "ResNet-50"

    def __init__(self, num_classes: int = 2,
                 pretrained: bool = False) -> None:
        import torchvision

        weights = (
            torchvision.models.ResNet50_Weights.IMAGENET1K_V2
            if pretrained else None
        )
        net = torchvision.models.resnet50(weights=weights)
        trunk = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3, net.layer4,
        )
        super().__init__(trunk, feature_dim=2048, num_classes=num_classes)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.feature_extractor[-1]


#: Registry consumed by config-driven construction.
BACKBONES: Dict[str, Type[DeepfakeNet]] = {
    "xception": XceptionDeepfakeNet,
    "efficientnet_b0": EfficientNetDeepfakeNet,
    "resnet50": ResNetDeepfakeNet,
}

_PRETRAINED_CAPABLE = (EfficientNetDeepfakeNet, ResNetDeepfakeNet)


def build_model(backbone: str, num_classes: int = 2,
                pretrained: bool = False) -> DeepfakeNet:
    """Build the classifier architecture named by *backbone*.

    Args:
        backbone: Key of :data:`BACKBONES` (case-insensitive).
        num_classes: Output classes (2 = REAL / DEEPFAKE).
        pretrained: Initialise torchvision backbones with ImageNet
            weights (used only during training; inference always loads
            the project checkpoint).

    Raises:
        ValueError for unknown backbones.
    """
    key = backbone.strip().lower()
    if key not in BACKBONES:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Available: {', '.join(BACKBONES)}"
        )
    cls: Type[DeepfakeNet] = BACKBONES[key]
    if pretrained and cls in _PRETRAINED_CAPABLE:
        model = cls(num_classes=num_classes, pretrained=True)
    else:
        model = cls(num_classes=num_classes)
    logger.info("Built %s%s", model.architecture_name,
                " (ImageNet init)" if pretrained and cls in _PRETRAINED_CAPABLE else "")
    return model


def predict_logits(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Run a no-grad forward pass and return softmax probabilities."""
    model.eval()
    with torch.inference_mode():
        logits = model(batch)
    return F.softmax(logits, dim=1)


class ImageDeepfakeDetector:
    """High-level single-image inference wrapper around a loaded model."""

    def __init__(self, model) -> None:  # type: ignore[no-untyped-def]
        # ``model`` is a models.model_loader.DeepfakeModel.
        self._model = model.module
        self._info = model
        self.device = model.device

        from preprocessing.image_preprocessing import build_inference_transform

        self._transform = build_inference_transform()

    @property
    def backbone(self) -> str:
        return self._info.backbone

    def predict_images(self, images):
        """Return DEEPFAKE probabilities for a list of RGB PIL images."""
        import numpy as np
        from PIL import Image as PILImage

        if not images:
            return np.empty(0, dtype=np.float64)

        tensors = torch.stack(
            [self._transform(PILImage.fromarray(img) if isinstance(img, np.ndarray) else img)
             for img in images]
        ).to(self.device)

        self._model.to(self.device)
        self._model.eval()
        with torch.inference_mode():
            probs = F.softmax(self._model(tensors), dim=1)
        return probs[:, 1].detach().cpu().numpy()
