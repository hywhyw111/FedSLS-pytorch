import argparse
import datetime
import logging
import os
import pickle
from typing import Any, Dict

import yaml

from src.server import Server
from src.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedSLS: Exploring Federated Aggregation in Saliency Latent Space")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML configuration file.")
    parser.add_argument("--algorithm", type=str, choices=["fedsls", "fedavg", "fedls"], help="Federated aggregation algorithm.")
    parser.add_argument("--dataset", type=str, help="Dataset name (CIFAR10, CIFAR100, CINIC10, TINY-IMAGENET).")
    parser.add_argument("--data_path", type=str, help="Root directory containing datasets.")
    parser.add_argument("--model", type=str, help="Model architecture (resnet18, resnet50, cnn2, cnn, twonn, vit).")
    parser.add_argument("--alpha", type=float, help="Dirichlet concentration parameter controlling non-IID heterogeneity.")
    parser.add_argument("--tau", type=float, help="Layer attenuation coefficient tau for FedSLS.")
    parser.add_argument("--num_clients", type=int, help="Total number of clients K.")
    parser.add_argument("--fraction", type=float, help="Client participation fraction C per round.")
    parser.add_argument("--rounds", type=int, help="Total global communication rounds R.")
    parser.add_argument("--local_epochs", type=int, help="Local SGD epochs E per round.")
    parser.add_argument("--adapt_epochs", type=int, help="Local task-adaptation epochs before GBP saliency extraction.")
    parser.add_argument("--batch_size", type=int, help="Mini-batch size B.")
    parser.add_argument("--lr", type=float, help="Local SGD learning rate.")
    parser.add_argument("--f", type=int, choices=[2, 4, 8], help="Downsampling factor for FedSL ablation.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--device", type=str, help="Computation device (e.g., cuda:0, cpu).")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet pretrained backbone initialization.")
    parser.add_argument("--log_path", type=str, help="Directory to store logs, checkpoints, and results.")
    parser.add_argument("--no_tensorboard", action="store_true", help="Disable TensorBoard logging.")
    return parser.parse_args()


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        docs = list(yaml.safe_load_all(f))
    if len(docs) == 1:
        return docs[0]
    merged: Dict[str, Any] = {}
    for doc in docs:
        if isinstance(doc, dict):
            merged.update(doc)
    return merged


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    global_cfg = cfg.setdefault("global_config", {})
    data_cfg = cfg.setdefault("data_config", {})
    fed_cfg = cfg.setdefault("fed_config", {})
    optim_cfg = cfg.setdefault("optim_config", {})
    model_cfg = cfg.setdefault("model_config", {})
    log_cfg = cfg.setdefault("log_config", {})

    if args.seed is not None:
        global_cfg["seed"] = args.seed
    if args.device is not None:
        global_cfg["device"] = args.device
    if args.dataset is not None:
        data_cfg["dataset_name"] = args.dataset
    if args.data_path is not None:
        data_cfg["data_path"] = args.data_path
    if args.model is not None:
        model_cfg["name"] = args.model
    if args.no_pretrained:
        model_cfg["pretrained"] = False
    if args.algorithm is not None:
        fed_cfg["algorithm"] = args.algorithm
    if args.alpha is not None:
        fed_cfg["alpha"] = args.alpha
    if args.tau is not None:
        fed_cfg["tau"] = args.tau
    if args.num_clients is not None:
        fed_cfg["K"] = args.num_clients
    if args.fraction is not None:
        fed_cfg["C"] = args.fraction
    if args.rounds is not None:
        fed_cfg["R"] = args.rounds
    if args.local_epochs is not None:
        fed_cfg["E"] = args.local_epochs
    if args.adapt_epochs is not None:
        fed_cfg["adapt_epochs"] = args.adapt_epochs
    if args.batch_size is not None:
        fed_cfg["B"] = args.batch_size
    if args.f is not None:
        fed_cfg["f"] = args.f
    if args.lr is not None:
        optim_cfg["lr"] = args.lr
    if args.log_path is not None:
        log_cfg["log_path"] = args.log_path
    if args.no_tensorboard:
        log_cfg["use_tensorboard"] = False

    return cfg


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    global_config = cfg["global_config"]
    data_config = cfg["data_config"]
    fed_config = cfg["fed_config"]
    optim_config = cfg["optim_config"]
    init_config = cfg.get("init_config", {})
    model_config = cfg["model_config"]
    log_config = cfg.get("log_config", {})

    set_seed(int(global_config.get("seed", 42)))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{fed_config.get('algorithm', 'fedsls')}_{data_config.get('dataset_name', 'CIFAR10')}_alpha{fed_config.get('alpha', 0.05)}_{timestamp}"
    run_dir = os.path.join(log_config.get("log_path", "./logs"), run_name)
    os.makedirs(run_dir, exist_ok=True)
    global_config["log_path"] = run_dir

    logging.basicConfig(
        filename=os.path.join(run_dir, log_config.get("log_name", "FL.log")),
        level=logging.INFO,
        format="[%(levelname)s](%(asctime)s) %(message)s",
        datefmt="%Y/%m/%d %H:%M:%S",
    )

    writer = None
    if log_config.get("use_tensorboard", True):
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=run_dir)
        except Exception as exc:
            logging.warning("TensorBoard disabled (%s).", exc)

    with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    server = Server(
        writer=writer,
        model_config=model_config,
        global_config=global_config,
        data_config=data_config,
        init_config=init_config,
        fed_config=fed_config,
        optim_config=optim_config,
    )
    results = server.fit()

    with open(os.path.join(run_dir, "results.pkl"), "wb") as f:
        pickle.dump(results, f)

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
