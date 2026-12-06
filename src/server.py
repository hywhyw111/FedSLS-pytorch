import copy
import gc
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .client import Client
from .models import build_model
from .utils import create_datasets, init_net

logger = logging.getLogger(__name__)


class Server:
    """Central federated server orchestrating saliency extraction, client updates, and aggregation."""

    def __init__(
        self,
        writer: Any = None,
        model_config: Optional[Dict[str, Any]] = None,
        global_config: Optional[Dict[str, Any]] = None,
        data_config: Optional[Dict[str, Any]] = None,
        init_config: Optional[Dict[str, Any]] = None,
        fed_config: Optional[Dict[str, Any]] = None,
        optim_config: Optional[Dict[str, Any]] = None,
    ):
        model_config = model_config or {}
        global_config = global_config or {}
        data_config = data_config or {}
        init_config = init_config or {}
        fed_config = fed_config or {}
        optim_config = optim_config or {}

        self.writer = writer
        self.clients: List[Client] = []
        self._round = 0

        self.seed: int = int(global_config.get("seed", 42))
        requested_device = global_config.get("device", "cuda:0")
        if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", requested_device)
            self.device = "cpu"
        else:
            self.device = requested_device

        self.data_path: str = data_config.get("data_path", "./data")
        self.dataset_name: str = data_config.get("dataset_name", "CIFAR10")
        self.iid: bool = bool(data_config.get("iid", False))

        self.init_config = init_config
        self.alg: str = str(fed_config.get("algorithm", "fedsls")).lower()
        self.fraction: float = float(fed_config.get("C", 0.1))
        self.num_clients: int = int(fed_config.get("K", 100))
        self.num_rounds: int = int(fed_config.get("R", 2000))
        self.local_epochs: int = int(fed_config.get("E", 10))
        self.adapt_epochs: int = int(fed_config.get("adapt_epochs", 5))
        self.batch_size: int = int(fed_config.get("B", 64))
        self.criterion: str = fed_config.get("criterion", "torch.nn.CrossEntropyLoss")
        self.optimizer: str = fed_config.get("optimizer", "torch.optim.SGD")
        self.alpha: float = float(fed_config.get("alpha", 0.05))
        self.tau: float = float(fed_config.get("tau", 0.5))
        self.f: int = int(fed_config.get("f", 2))
        self.optim_config = optim_config

        self.model_name: str = model_config.get("name", "resnet18")
        if model_config.get("ViT", False):
            self.model_name = "vit"
        self.pretrained: bool = bool(model_config.get("pretrained", True))
        self.pretrained_path: Optional[str] = model_config.get("pretrained_path", None)

        self.log_path: str = global_config.get("log_path", "./logs")
        self.save_checkpoints: bool = bool(global_config.get("save_checkpoints", True))

        self.model = None
        self.initial_state: Optional[Dict[str, torch.Tensor]] = None
        self.train_dataset = None
        self.local_datasets = []
        self.test_dataset = None
        self.dataloader: Optional[DataLoader] = None
        self.num_classes = 0
        self.in_channels = 3
        self.image_size = 32

        self.results: Dict[str, List[float]] = {
            "loss": [],
            "accuracy": [],
            "kappa": [],
            "aa": [],
        }

    def _build_and_init_model(self) -> None:
        self.model = build_model(
            model_name=self.model_name,
            num_classes=self.num_classes,
            pretrained=self.pretrained,
            pretrained_path=self.pretrained_path,
            in_channels=self.in_channels,
            image_size=self.image_size,
        )
        torch.manual_seed(self.seed)
        self.model = init_net(
            self.model,
            init_type=self.init_config.get("init_type", "xavier"),
            init_gain=float(self.init_config.get("init_gain", 1.0)),
            device="cpu",
            apply_init=not self.pretrained,
        )
        self.initial_state = copy.deepcopy(self.model.state_dict())

    def create_clients(self, local_datasets) -> List[Client]:
        """Instantiate Client objects for each partitioned local dataset."""
        clients = []
        for k, dataset in enumerate(local_datasets):
            clients.append(
                Client(
                    client_id=k,
                    local_data=dataset,
                    device=self.device,
                    dataset_name=self.dataset_name,
                )
            )
        logger.info("[Round: %04d] Created %d clients.", self._round, len(clients))
        return clients

    def setup_clients(self) -> None:
        """Configure dataloaders and optimizer settings on all clients."""
        for client in self.clients:
            client.setup(
                batch_size=self.batch_size,
                num_local_epochs=self.local_epochs,
                criterion=self.criterion,
                optimizer=self.optimizer,
                optim_config=self.optim_config,
            )

    def transmit_model(self, sampled_client_indices: Optional[List[int]] = None) -> None:
        """Broadcast global model weights to selected (or all) clients."""
        targets = self.clients if sampled_client_indices is None else [self.clients[i] for i in sampled_client_indices]
        for client in targets:
            client.model = copy.deepcopy(self.model)

    def sample_clients(self) -> List[int]:
        """Sample ``max(int(C * K), 1)`` clients uniformly at random without replacement."""
        num_sampled = max(int(self.fraction * self.num_clients), 1)
        num_sampled = min(num_sampled, len(self.clients))
        return sorted(np.random.choice(len(self.clients), size=num_sampled, replace=False).tolist())

    def update_selected_clients(self, sampled_client_indices: List[int]) -> int:
        """Run local SGD on sampled clients and return total sample count."""
        selected_total_size = 0
        for idx in tqdm(sampled_client_indices, desc=f"Round {self._round} Clients", leave=False):
            self.clients[idx].client_update()
            selected_total_size += len(self.clients[idx])
        return selected_total_size

    def average_model(self, sampled_client_indices: List[int], coefficients: List[float]) -> None:
        """Compute weighted parameter aggregation across sampled clients."""
        averaged_weights: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        global_state = self.model.state_dict()

        for it, idx in enumerate(sampled_client_indices):
            local_weights = self.clients[idx].model.state_dict()
            coeff = float(coefficients[it])
            for key, g_tensor in global_state.items():
                l_tensor = local_weights[key].detach().to("cpu")
                if g_tensor.is_floating_point():
                    weighted = coeff * l_tensor
                    averaged_weights[key] = weighted if it == 0 else averaged_weights[key] + weighted
                else:
                    # Keep integer buffers (e.g. BatchNorm.num_batches_tracked) cleanly typed
                    if it == 0:
                        averaged_weights[key] = l_tensor.clone()

        self.model.load_state_dict(averaged_weights)

    def _compute_mixing_coefficients(
        self,
        sampled_client_indices: List[int],
        selected_total_size: int,
        saliency_weights: Optional[List[float]] = None,
    ) -> List[float]:
        if self.alg == "fedavg":
            if selected_total_size <= 0:
                return [1.0 / len(sampled_client_indices)] * len(sampled_client_indices)
            return [len(self.clients[idx]) / selected_total_size for idx in sampled_client_indices]

        if self.alg in ("fedsls", "fedls"):
            assert saliency_weights is not None, f"Algorithm '{self.alg}' requires precomputed client weights."
            raw = [max(float(saliency_weights[idx]), 0.0) for idx in sampled_client_indices]
            total = sum(raw)
            if total <= 0.0:
                logger.warning("Sum of client saliency weights is zero; falling back to uniform aggregation.")
                return [1.0 / len(sampled_client_indices)] * len(sampled_client_indices)
            return [w / total for w in raw]

        raise ValueError(f"Unsupported algorithm '{self.alg}'. Choose from: fedsls, fedavg, fedls.")

    def train_federated_model(self, saliency_weights: Optional[List[float]] = None) -> None:
        """Execute one federated communication round: sample, broadcast, local train, aggregate."""
        sampled_client_indices = self.sample_clients()
        self.transmit_model(sampled_client_indices)
        selected_total_size = self.update_selected_clients(sampled_client_indices)
        coefficients = self._compute_mixing_coefficients(sampled_client_indices, selected_total_size, saliency_weights)
        self.average_model(sampled_client_indices, coefficients)

    def evaluate_global_model(self):
        """Evaluate global model on the hold-out test set for loss, accuracy, Kappa, and AA."""
        assert self.model is not None and self.dataloader is not None
        self.model.eval()
        self.model.to(self.device)

        criterion = (
            torch.nn.CrossEntropyLoss()
            if "crossentropyloss" in self.criterion.lower()
            else eval(self.criterion)()
        )

        test_loss = 0.0
        correct = 0
        total = 0
        conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

        with torch.no_grad():
            for data, labels in self.dataloader:
                data = data.float().to(self.device)
                labels = labels.long().to(self.device)
                outputs = self.model(data)
                test_loss += criterion(outputs, labels).item()

                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                for p, t in zip(preds.cpu().numpy(), labels.cpu().numpy()):
                    conf_matrix[p, t] += 1

        self.model.to("cpu")

        avg_loss = test_loss / max(len(self.dataloader), 1)
        accuracy = correct / max(total, 1)

        # Average per-class accuracy (AA) over classes present in test set
        class_totals = conf_matrix.sum(axis=0)
        valid_classes = class_totals > 0
        per_class_acc = np.zeros(self.num_classes, dtype=np.float64)
        per_class_acc[valid_classes] = np.diag(conf_matrix)[valid_classes] / class_totals[valid_classes]
        aa = float(per_class_acc[valid_classes].mean()) if valid_classes.any() else 0.0

        # Cohen's Kappa
        total_count = conf_matrix.sum()
        if total_count > 0:
            p_o = np.trace(conf_matrix) / total_count
            p_e = np.sum(conf_matrix.sum(axis=0) * conf_matrix.sum(axis=1)) / (total_count * total_count)
            kappa = float((p_o - p_e) / (1.0 - p_e)) if (1.0 - p_e) > 1e-12 else 0.0
        else:
            kappa = 0.0

        return avg_loss, accuracy, kappa, aa

    def _compute_client_weights(self) -> Optional[List[float]]:
        """Compute one-shot static client aggregation weights R_k prior to federated rounds."""
        if self.alg == "fedavg":
            return None

        weights: List[float] = []
        desc = "Extracting Saliency Weights (FedSLS)" if self.alg == "fedsls" else f"Extracting Vanilla Latent Weights (FedSL f={self.f})"

        for k, client in enumerate(tqdm(self.clients, desc=desc, leave=False)):
            client.model = copy.deepcopy(self.model)
            if self.alg == "fedsls":
                w_k = client.saliency_calculate(tau=self.tau, adapt_epochs=self.adapt_epochs)
            elif self.alg == "fedls":
                w_k = client.ablation_study_downsampling(f=self.f)
            else:
                raise ValueError(f"Unsupported algorithm '{self.alg}'.")
            weights.append(float(w_k))
            client.model = None
            if (k + 1) % 20 == 0:
                gc.collect()

        logger.info("[Round: 0000] Computed %s weights for %d clients (mean=%.4f, std=%.4f).",
                    self.alg.upper(), len(weights), float(np.mean(weights)), float(np.std(weights)))
        return weights

    def _log_round(self, loss: float, acc: float, kappa: float, aa: float) -> None:
        if self.writer is not None:
            tag = f"{self.alg}_{self.dataset_name}_alpha{self.alpha}"
            self.writer.add_scalar(f"Loss/{tag}", loss, self._round)
            self.writer.add_scalar(f"Accuracy/{tag}", acc, self._round)
            self.writer.add_scalar(f"Kappa/{tag}", kappa, self._round)
            self.writer.add_scalar(f"AA/{tag}", aa, self._round)

        msg = (
            f"[Round: {self._round:04d}/{self.num_rounds:04d}] "
            f"Loss: {loss:.4f} | Acc: {100.0 * acc:.2f}% | Kappa: {kappa:.4f} | AA: {100.0 * aa:.2f}%"
        )
        print(msg, flush=True)
        logger.info(msg)

    def fit(self) -> Dict[str, List[float]]:
        """Run the full FedSLS / FedAvg / FedSL training and evaluation pipeline."""
        assert self._round == 0
        self.results = {"loss": [], "accuracy": [], "kappa": [], "aa": []}

        (
            self.train_dataset,
            self.local_datasets,
            self.test_dataset,
            self.num_classes,
            self.in_channels,
            self.image_size,
        ) = create_datasets(
            data_path=self.data_path,
            dataset_name=self.dataset_name,
            num_clients=self.num_clients,
            alpha=self.alpha,
            iid=self.iid,
            batch_size=self.batch_size,
            seed=self.seed,
        )

        self._build_and_init_model()
        num_params = sum(p.numel() for p in self.model.parameters())
        msg = f"[Round: 0000] Initialized {self.model_name} for {self.dataset_name} (#params={num_params:,}, classes={self.num_classes})."
        print(msg, flush=True)
        logger.info(msg)

        self.dataloader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False)
        self.clients = self.create_clients(self.local_datasets)
        self.setup_clients()

        # Algorithm 2 lines 4-11: one-shot client saliency / latent weight computation
        client_weights = self._compute_client_weights()

        # Ensure global model starts from the clean initial parameters for federated training
        self.model.load_state_dict(copy.deepcopy(self.initial_state))

        best_acc = -1.0
        ckpt_dir = os.path.join(self.log_path, "checkpoints")
        if self.save_checkpoints:
            os.makedirs(ckpt_dir, exist_ok=True)

        # Algorithm 2 lines 13-28: federated communication rounds
        for r in range(self.num_rounds):
            self._round = r + 1
            self.train_federated_model(saliency_weights=client_weights)
            test_loss, test_acc, kappa, aa = self.evaluate_global_model()

            self.results["loss"].append(test_loss)
            self.results["accuracy"].append(test_acc)
            self.results["kappa"].append(kappa)
            self.results["aa"].append(aa)
            self._log_round(test_loss, test_acc, kappa, aa)

            if self.save_checkpoints and test_acc > best_acc:
                best_acc = test_acc
                ckpt_name = f"{self.model_name}_{self.dataset_name}_{self.alg}_alpha{self.alpha}_best.pt"
                torch.save(self.model.state_dict(), os.path.join(ckpt_dir, ckpt_name))

        if self.results["accuracy"]:
            summary = (
                f"Training finished! Best Acc: {100.0 * max(self.results['accuracy']):.2f}% | "
                f"Best Kappa: {max(self.results['kappa']):.4f} | "
                f"Best AA: {100.0 * max(self.results['aa']):.2f}%"
            )
            print(summary, flush=True)
            logger.info(summary)

        return self.results

    # Backward-compatible alias
    def fit_pretrainsaliency(self) -> Dict[str, List[float]]:
        return self.fit()
