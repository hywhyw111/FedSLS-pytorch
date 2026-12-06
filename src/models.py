import os
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models


class TwoNN(nn.Module):
    """Two-hidden-layer MLP baseline for tabular/flattened image inputs."""

    def __init__(
        self,
        name: str = "TwoNN",
        in_features: int = 784,
        num_hiddens: int = 200,
        num_classes: int = 10,
    ):
        super().__init__()
        self.name = name
        self.activation = nn.ReLU(inplace=False)
        self.fc1 = nn.Linear(in_features=in_features, out_features=num_hiddens, bias=True)
        self.fc2 = nn.Linear(in_features=num_hiddens, out_features=num_hiddens, bias=True)
        self.fc3 = nn.Linear(in_features=num_hiddens, out_features=num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.view(x.size(0), -1)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return self.fc3(x)


class CNN(nn.Module):
    """2-layer CNN baseline for 28x28 grayscale inputs."""

    def __init__(
        self,
        name: str = "CNN",
        in_channels: int = 1,
        hidden_channels: int = 32,
        num_hiddens: int = 512,
        num_classes: int = 10,
    ):
        super().__init__()
        self.name = name
        self.activation = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=5, padding=1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=5, padding=1, stride=1, bias=False)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, padding=1)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear((hidden_channels * 2) * (7 * 7), num_hiddens, bias=False)
        self.fc2 = nn.Linear(num_hiddens, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool1(self.activation(self.conv1(x)))
        x = self.maxpool2(self.activation(self.conv2(x)))
        x = self.flatten(x)
        x = self.activation(self.fc1(x))
        return self.fc2(x)


class CNN2(nn.Module):
    """2-layer CNN baseline for 32x32 RGB inputs (e.g., CIFAR-10)."""

    def __init__(
        self,
        name: str = "CNN2",
        in_channels: int = 3,
        hidden_channels: int = 64,
        num_hiddens: int = 512,
        num_classes: int = 10,
    ):
        super().__init__()
        self.name = name
        self.activation = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=5, padding=1, stride=1, bias=False)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=5, padding=1, stride=1, bias=False)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, padding=1)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear((hidden_channels * 2) * (8 * 8), num_hiddens, bias=False)
        self.fc2 = nn.Linear(num_hiddens, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool1(self.activation(self.conv1(x)))
        x = self.maxpool2(self.activation(self.conv2(x)))
        x = self.flatten(x)
        x = self.activation(self.fc1(x))
        return self.fc2(x)


class Encoder2x(nn.Module):
    """Vanilla downsampling encoder (2x spatial compression) for the FedSL ablation."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class Encoder4x(nn.Module):
    """Vanilla downsampling encoder (4x spatial compression) for the FedSL ablation."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


class Encoder8x(nn.Module):
    """Vanilla downsampling encoder (8x spatial compression) for the FedSL ablation."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


def _load_resnet_backbone(arch: str, pretrained: bool, pretrained_path: Optional[str]) -> nn.Module:
    """Instantiate ResNet18 or ResNet50 and optionally load ImageNet or local weights."""
    constructors = {
        "resnet18": (tv_models.resnet18, "ResNet18_Weights"),
        "resnet50": (tv_models.resnet50, "ResNet50_Weights"),
    }
    fn, weights_attr = constructors[arch]

    if pretrained_path and os.path.isfile(pretrained_path):
        model = fn(weights=None) if hasattr(tv_models, weights_attr) else fn(pretrained=False)
        try:
            state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(pretrained_path, map_location="cpu")
        model.load_state_dict(state)
        return model

    if hasattr(tv_models, weights_attr):
        weights = getattr(tv_models, weights_attr).DEFAULT if pretrained else None
        return fn(weights=weights)

    return fn(pretrained=pretrained)


def set_relu_inplace(model: nn.Module, inplace: bool = False) -> dict:
    """Set ``inplace`` on all ``nn.ReLU`` layers and return previous settings for restoration."""
    prev_states = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            prev_states[name] = module.inplace
            module.inplace = inplace
    return prev_states


def restore_relu_inplace(model: nn.Module, prev_states: dict) -> None:
    """Restore ``inplace`` flags on ``nn.ReLU`` modules from a state map."""
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU) and name in prev_states:
            module.inplace = prev_states[name]


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    pretrained_path: Optional[str] = None,
    in_channels: int = 3,
    image_size: int = 32,
) -> nn.Module:
    """Create a backbone model configured for the target dataset.

    Args:
        model_name: One of ``resnet18``, ``resnet50``, ``cnn2``, ``cnn``, ``twonn``, or ``vit``.
        num_classes: Number of target classification classes.
        pretrained: Whether to load official PyTorch ImageNet weights for ResNet models.
        pretrained_path: Optional local checkpoint path for ResNet initialization.
        in_channels: Input image channels (3 for RGB, 1 for grayscale).
        image_size: Spatial image size (used when ``model_name == 'vit'``).

    Returns:
        Configured ``nn.Module`` instance.
    """
    name = model_name.lower()

    if name in ("resnet18", "resnet50"):
        model = _load_resnet_backbone(name, pretrained=pretrained, pretrained_path=pretrained_path)
        if in_channels != 3:
            model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "cnn2":
        return CNN2(in_channels=in_channels, num_classes=num_classes)

    if name == "cnn":
        return CNN(in_channels=in_channels, num_classes=num_classes)

    if name == "twonn":
        return TwoNN(in_features=in_channels * image_size * image_size, num_classes=num_classes)

    if name == "vit":
        try:
            from vit_pytorch import SimpleViT
        except ImportError as exc:
            raise ImportError(
                "model_name='vit' requires the 'vit-pytorch' package. "
                "Install it with: pip install vit-pytorch"
            ) from exc
        return SimpleViT(
            image_size=image_size,
            patch_size=4,
            num_classes=num_classes,
            dim=256,
            depth=6,
            heads=8,
            mlp_dim=128,
            channels=in_channels,
        )

    raise ValueError(
        f"Unsupported model_name '{model_name}'. "
        "Choose from: resnet18, resnet50, cnn2, cnn, twonn, vit."
    )
