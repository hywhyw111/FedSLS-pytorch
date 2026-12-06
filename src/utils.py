import logging
import os
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import torchvision
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def init_weights(model: nn.Module, init_type: str = "xavier", init_gain: float = 1.0) -> None:
    """Initialize network weights for Conv, Linear, and Normalization layers."""

    def init_func(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if hasattr(m, "weight") and ("Conv" in classname or "Linear" in classname):
            if init_type == "normal":
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            elif init_type == "orthogonal":
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f"Initialization method '{init_type}' is not implemented.")
            if hasattr(m, "bias") and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif "BatchNorm2d" in classname or "InstanceNorm2d" in classname:
            if hasattr(m, "weight") and m.weight is not None:
                init.normal_(m.weight.data, 1.0, init_gain)
            if hasattr(m, "bias") and m.bias is not None:
                init.constant_(m.bias.data, 0.0)

    model.apply(init_func)


def init_net(
    model: nn.Module,
    init_type: str = "xavier",
    init_gain: float = 1.0,
    device: str = "cpu",
    apply_init: bool = True,
) -> nn.Module:
    """Move model to target device and optionally initialize weights."""
    model = model.to(device)
    if apply_init:
        init_weights(model, init_type=init_type, init_gain=init_gain)
    return model


class _TinyImageNetValDataset(Dataset):
    """Loader for Tiny-ImageNet validation split using val_annotations.txt."""

    def __init__(self, val_dir: str, class_to_idx: dict, transform=None):
        self.samples: List[Tuple[str, int]] = []
        self.transform = transform
        ann_path = os.path.join(val_dir, "val_annotations.txt")
        img_dir = os.path.join(val_dir, "images")
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                fname, wnid = parts[0], parts[1]
                if wnid in class_to_idx:
                    self.samples.append((os.path.join(img_dir, fname), class_to_idx[wnid]))
        self.targets = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, target = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def _extract_targets(dataset: Dataset) -> np.ndarray:
    """Extract integer target array from a torchvision or ImageFolder dataset."""
    if hasattr(dataset, "targets"):
        targets = dataset.targets
        return np.asarray(targets.cpu() if torch.is_tensor(targets) else targets, dtype=np.int64)
    if hasattr(dataset, "samples"):
        return np.asarray([s[1] for s in dataset.samples], dtype=np.int64)
    return np.asarray([dataset[i][1] for i in range(len(dataset))], dtype=np.int64)


def split_dataset(
    train_dataset: Dataset,
    class_num: int,
    client_num: int,
    non_iid_alpha: float,
    iid: bool,
    batch_size: int,
    seed: int = 42,
) -> List[Subset]:
    """Partition ``train_dataset`` across ``client_num`` clients via IID or Dirichlet-alpha non-IID."""
    rng = np.random.default_rng(seed)
    targets = _extract_targets(train_dataset)
    class_indices = [np.where(targets == y)[0] for y in range(class_num)]

    if iid:
        client_indices = [[] for _ in range(client_num)]
        for c_idx in class_indices:
            perm = rng.permutation(c_idx)
            splits = np.array_split(perm, client_num)
            for k, split in enumerate(splits):
                client_indices[k].extend(split.tolist())
        return [Subset(train_dataset, rng.permutation(idcs).tolist()) for idcs in client_indices]

    # Dirichlet-alpha partitioning with retry to avoid empty/degenerate clients
    min_samples = max(1, min(batch_size, len(train_dataset) // (client_num * 2)))
    best_indices = None
    best_min_len = -1

    for _ in range(200):
        client_indices = [[] for _ in range(client_num)]
        for c_idx in class_indices:
            if len(c_idx) == 0:
                continue
            perm = rng.permutation(c_idx)
            proportions = rng.dirichlet(np.full(client_num, non_iid_alpha))
            # Avoid splitting empty tails beyond remaining samples
            cum_probs = np.cumsum(proportions)[:-1]
            split_points = (cum_probs * len(perm)).astype(int)
            for k, shard in enumerate(np.split(perm, split_points)):
                client_indices[k].extend(shard.tolist())

        min_len = min(len(idcs) for idcs in client_indices)
        if min_len > best_min_len:
            best_min_len = min_len
            best_indices = client_indices
        if min_len >= min_samples:
            break

    # Ensure every client has at least 1 sample if an extreme alpha left any client empty
    if best_min_len == 0:
        for k in range(client_num):
            if len(best_indices[k]) == 0:
                donor = max(range(client_num), key=lambda j: len(best_indices[j]))
                best_indices[k].append(best_indices[donor].pop())

    return [Subset(train_dataset, rng.permutation(idcs).tolist()) for idcs in best_indices]


def create_datasets(
    data_path: str,
    dataset_name: str,
    num_clients: int,
    alpha: float = 0.5,
    iid: bool = False,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[Dataset, List[Subset], Dataset, int, int, int]:
    """Load dataset and partition training data across federated clients.

    Returns:
        ``(train_dataset, client_train_datasets, test_dataset, num_classes, in_channels, image_size)``
    """
    name = dataset_name.upper()

    if name == "CIFAR10":
        num_classes, in_channels, image_size = 10, 3, 32
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=train_transform)
        test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=test_transform)

    elif name == "CIFAR100":
        num_classes, in_channels, image_size = 100, 3, 32
        mean = (0.5071, 0.4865, 0.4409)
        std = (0.2673, 0.2564, 0.2762)
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_dataset = torchvision.datasets.CIFAR100(root=data_path, train=True, download=True, transform=train_transform)
        test_dataset = torchvision.datasets.CIFAR100(root=data_path, train=False, download=True, transform=test_transform)

    elif name in ("CINIC10", "CINIC-10"):
        num_classes, in_channels, image_size = 10, 3, 32
        cinic_root = os.path.join(data_path, "cinic-10")
        if not os.path.isdir(os.path.join(cinic_root, "train")):
            raise FileNotFoundError(
                f"CINIC-10 not found at '{cinic_root}'. "
                "Please download CINIC-10 and extract it under '<data_path>/cinic-10/{train,test}'."
            )
        mean = (0.47889522, 0.47227842, 0.43047404)
        std = (0.24205776, 0.23828046, 0.25874835)
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_dataset = torchvision.datasets.ImageFolder(root=os.path.join(cinic_root, "train"), transform=train_transform)
        test_dataset = torchvision.datasets.ImageFolder(root=os.path.join(cinic_root, "test"), transform=test_transform)

    elif name in ("TINY-IMAGENET", "TINYIMAGENET", "TINY_IMAGENET"):
        num_classes, in_channels, image_size = 200, 3, 64
        tiny_root = os.path.join(data_path, "tiny-imagenet-200")
        train_dir = os.path.join(tiny_root, "train")
        val_dir = os.path.join(tiny_root, "val")
        if not os.path.isdir(train_dir):
            raise FileNotFoundError(
                f"Tiny-ImageNet not found at '{tiny_root}'. "
                "Please download tiny-imagenet-200 and extract it under '<data_path>/tiny-imagenet-200/'."
            )
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        train_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=train_transform)
        ann_file = os.path.join(val_dir, "val_annotations.txt")
        if os.path.isfile(ann_file) and os.path.isdir(os.path.join(val_dir, "images")):
            test_dataset = _TinyImageNetValDataset(val_dir, train_dataset.class_to_idx, transform=test_transform)
        else:
            test_dataset = torchvision.datasets.ImageFolder(root=val_dir, transform=test_transform)

    elif name == "MNIST":
        num_classes, in_channels, image_size = 10, 1, 28
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = torchvision.datasets.MNIST(root=data_path, train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.MNIST(root=data_path, train=False, download=True, transform=transform)

    elif name == "EMNIST":
        num_classes, in_channels, image_size = 62, 1, 28
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = torchvision.datasets.EMNIST(
            root=data_path, split="byclass", train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.EMNIST(
            root=data_path, split="byclass", train=False, download=True, transform=transform
        )

    else:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. "
            "Choose from: CIFAR10, CIFAR100, CINIC10, TINY-IMAGENET, MNIST, EMNIST."
        )

    client_train_datasets = split_dataset(
        train_dataset=train_dataset,
        class_num=num_classes,
        client_num=num_clients,
        non_iid_alpha=alpha,
        iid=iid,
        batch_size=batch_size,
        seed=seed,
    )

    return train_dataset, client_train_datasets, test_dataset, num_classes, in_channels, image_size
