import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, Dataset

from .models import Encoder2x, Encoder4x, Encoder8x, restore_relu_inplace, set_relu_inplace

logger = logging.getLogger(__name__)

_OPTIMIZERS = {
    "sgd": torch.optim.SGD,
    "torch.optim.sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "torch.optim.adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "torch.optim.adamw": torch.optim.AdamW,
}

_CRITERIA = {
    "crossentropyloss": nn.CrossEntropyLoss,
    "torch.nn.crossentropyloss": nn.CrossEntropyLoss,
}


def _resolve_optimizer(name: str):
    key = name.strip().lower()
    if key in _OPTIMIZERS:
        return _OPTIMIZERS[key]
    raise ValueError(f"Unsupported optimizer '{name}'. Supported: SGD, Adam, AdamW.")


def _resolve_criterion(name: str) -> nn.Module:
    key = name.strip().lower()
    if key in _CRITERIA:
        return _CRITERIA[key]()
    raise ValueError(f"Unsupported criterion '{name}'. Supported: CrossEntropyLoss.")


class Client:
    """Federated client holding private local data and executing local training and saliency encoding."""

    def __init__(self, client_id: int, local_data: Dataset, device: str, dataset_name: str):
        self.id = client_id
        self.data = local_data
        self.device = device
        self.dataset_name = dataset_name
        self.__model: Optional[nn.Module] = None

        self.batch_size = 64
        self.local_epoch = 1
        self.criterion_name = "torch.nn.CrossEntropyLoss"
        self.optimizer_name = "torch.optim.SGD"
        self.optim_config: Dict[str, Any] = {"lr": 0.01, "momentum": 0.9}

        self.dataloader: Optional[DataLoader] = None
        self.eval_dataloader: Optional[DataLoader] = None
        self.salience_norm: float = 0.0

    @property
    def model(self) -> Optional[nn.Module]:
        return self.__model

    @model.setter
    def model(self, model: nn.Module) -> None:
        self.__model = model

    def __len__(self) -> int:
        return len(self.data)

    def setup(
        self,
        batch_size: int = 64,
        num_local_epochs: int = 5,
        criterion: str = "torch.nn.CrossEntropyLoss",
        optimizer: str = "torch.optim.SGD",
        optim_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Configure dataloaders and local optimization hyperparameters."""
        self.batch_size = 128 if self.dataset_name.upper() in ("TINY-IMAGENET", "TINYIMAGENET", "TINY_IMAGENET") else batch_size
        drop_last = len(self.data) > self.batch_size
        self.dataloader = DataLoader(self.data, batch_size=self.batch_size, shuffle=True, drop_last=drop_last)
        self.eval_dataloader = DataLoader(self.data, batch_size=self.batch_size, shuffle=False, drop_last=False)
        self.local_epoch = num_local_epochs
        self.criterion_name = criterion
        self.optimizer_name = optimizer
        self.optim_config = dict(optim_config or {"lr": 0.01, "momentum": 0.9})

    def client_update(self, epochs: Optional[int] = None) -> None:
        """Train local model on the client's dataset."""
        assert self.model is not None and self.dataloader is not None
        num_epochs = self.local_epoch if epochs is None else epochs
        if num_epochs <= 0:
            return

        self.model.train()
        self.model.to(self.device)

        optimizer_cls = _resolve_optimizer(self.optimizer_name)
        optimizer = optimizer_cls(self.model.parameters(), **self.optim_config)
        criterion = _resolve_criterion(self.criterion_name)

        for _ in range(num_epochs):
            for data, labels in self.dataloader:
                data = data.float().to(self.device)
                labels = labels.long().to(self.device)

                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        self.model.to("cpu")

    def client_evaluate(self):
        """Evaluate local model on the client's local dataset."""
        assert self.model is not None and self.eval_dataloader is not None
        self.model.eval()
        self.model.to(self.device)

        criterion = _resolve_criterion(self.criterion_name)
        test_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for data, labels in self.eval_dataloader:
                data = data.float().to(self.device)
                labels = labels.long().to(self.device)
                outputs = self.model(data)
                test_loss += criterion(outputs, labels).item()
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        self.model.to("cpu")

        avg_loss = test_loss / max(len(self.eval_dataloader), 1)
        accuracy = correct / max(total, 1)
        logger.debug("[Client %04d] local loss=%.4f, acc=%.2f%%", self.id, avg_loss, 100.0 * accuracy)
        return avg_loss, accuracy

    def saliency_calculate(
        self,
        tau: float = 0.5,
        adapt_epochs: int = 5,
        channel_reduce: str = "mean",
        sample_reduction: str = "sum",
    ) -> float:
        """Compute client saliency weight R_k via Guided BackPropagation (Algorithm 1).

        1. Fine-tune (adapt) the initial model on local data for ``adapt_epochs``.
        2. Run Guided BackPropagation across all local samples to obtain layer-wise
           saliency latent variables G_{i,l,k}.
        3. Reduce across channels and compute per-sample spatial L2 norms N_{i,l,k}.
        4. Aggregate across layers with decaying weights w_l = tau^{l-1} to yield R_k.
        """
        assert self.model is not None and self.eval_dataloader is not None

        if adapt_epochs > 0:
            self.client_update(epochs=adapt_epochs)

        self.model.eval()
        self.model.to(self.device)

        activation_masks = []
        batch_conv_grads = []
        hooks = []

        # Temporarily disable inplace ReLU so full backward hooks run cleanly in PyTorch 2.x
        prev_relu_states = set_relu_inplace(self.model, inplace=False)

        def forward_relu_hook(module, inp, out):
            activation_masks.append((out.detach() > 0).to(out.dtype))

        def backward_relu_hook(module, grad_in, grad_out):
            mask = activation_masks.pop()
            positive_grad = torch.clamp(grad_out[0], min=0.0)
            return (positive_grad * mask,)

        def backward_conv_hook(module, grad_in, grad_out):
            batch_conv_grads.append(grad_out[0].detach())

        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                hooks.append(module.register_forward_hook(forward_relu_hook))
                hooks.append(module.register_full_backward_hook(backward_relu_hook))
            elif isinstance(module, nn.Conv2d):
                hooks.append(module.register_full_backward_hook(backward_conv_hook))

        layer_norm_sums = None
        total_samples = 0

        try:
            for inputs, _ in self.eval_dataloader:
                inputs = inputs.float().to(self.device)
                inputs.requires_grad_(True)

                activation_masks.clear()
                batch_conv_grads.clear()
                self.model.zero_grad(set_to_none=True)

                outputs = self.model(inputs)
                # Label-insensitive GBP: backpropagate from the predicted top-1 class score
                pred_idx = outputs.argmax(dim=1)
                one_hot = torch.zeros_like(outputs)
                one_hot.scatter_(1, pred_idx.unsqueeze(1), 1.0)
                outputs.backward(one_hot)

                # Backward hooks fire deep-to-shallow; reverse to obtain shallow-to-deep order
                shallow_to_deep_grads = list(reversed(batch_conv_grads))
                if layer_norm_sums is None:
                    layer_norm_sums = [0.0 for _ in range(len(shallow_to_deep_grads))]

                for layer_idx, grad in enumerate(shallow_to_deep_grads):
                    if channel_reduce == "max":
                        g_bar = grad.abs().max(dim=1).values
                    else:
                        g_bar = grad.abs().mean(dim=1)
                    per_sample_norm = torch.linalg.vector_norm(g_bar.flatten(1), ord=2, dim=1)
                    layer_norm_sums[layer_idx] += float(per_sample_norm.sum().item())

                total_samples += inputs.size(0)
                batch_conv_grads.clear()
                activation_masks.clear()
                self.model.zero_grad(set_to_none=True)
        finally:
            for hook in hooks:
                hook.remove()
            restore_relu_inplace(self.model, prev_relu_states)
            self.model.to("cpu")

        if not layer_norm_sums or total_samples == 0:
            self.salience_norm = 0.0
            return 0.0

        r_k = 0.0
        for layer_idx, norm_sum in enumerate(layer_norm_sums):
            layer_val = norm_sum if sample_reduction == "sum" else norm_sum / total_samples
            w_l = tau ** layer_idx
            r_k += w_l * layer_val

        self.salience_norm = float(r_k)
        return self.salience_norm

    def ablation_study_downsampling(self, f: int = 2) -> float:
        """Compute vanilla latent representation L2 weight for the FedSL ablation (f in {2, 4, 8})."""
        assert self.eval_dataloader is not None
        encoders = {2: Encoder2x, 4: Encoder4x, 8: Encoder8x}
        if f not in encoders:
            raise ValueError(f"Unsupported downsampling factor f={f}. Choose from 2, 4, 8.")

        in_channels = 1 if self.dataset_name.upper() in ("MNIST", "EMNIST") else 3
        encoder = encoders[f](in_channels=in_channels).to(self.device)
        encoder.eval()

        total_norm = 0.0
        with torch.no_grad():
            for inputs, _ in self.eval_dataloader:
                inputs = inputs.float().to(self.device)
                encoded = encoder.encode(inputs)
                encoded = encoded.mean(dim=1, keepdim=True)
                encoded = interpolate(encoded, size=(64, 64), mode="bilinear", align_corners=False).squeeze(1)
                norms = torch.linalg.vector_norm(encoded.flatten(1), ord=2, dim=1)
                total_norm += float(norms.sum().item())

        self.salience_norm = total_norm
        return total_norm
