<div align="center">

# FedSLS: Exploring Federated Aggregation in Saliency Latent Space

[![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-blue.svg)](https://doi.org/10.1145/3664647.3681278)
[![Paper](https://img.shields.io/badge/Paper-ACM%20DL-red.svg)](https://doi.org/10.1145/3664647.3681278)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 📢 News
- 🎉 **[2024.07]** Our paper **FedSLS** has been accepted to **ACM MM 2024**!
- 📄 **[2024.10]** Published in *Proceedings of the 32nd ACM International Conference on Multimedia (MM '24)*, pp. 7182–7190 ([ACM DL](https://doi.org/10.1145/3664647.3681278)).

---

## 💡 Overview

Data heterogeneity across clients biases parameter aggregation in Federated Learning (FL), causing client drift, slower convergence, and degraded global accuracy. Rather than relying solely on sample counts ($|D_k|$) or costly per-round gradient histories, **FedSLS** explores adaptive aggregation in the **Saliency Latent Space**:

1. **Guided Encoder (Task Adaptation + Saliency Embedding)**: After brief local task adaptation, each client transforms its deep CNN into a high visual-fidelity encoder via **Guided BackPropagation (GBP)** to extract shallow-to-deep saliency latent variables $G_{i,l,k}$.
2. **One-Shot Static Saliency Weighting**: Because GBP is label-insensitive and saliency feature maps remain consistent across classes, each client computes its saliency aggregation weight $R_k$ **only once** prior to federated rounds—combining channel-averaged L2 saliency norms across layers with decaying weights $w_l = \tau^{l-1}$ ($\tau = 0.5$)—eliminating per-round communication and straggler overhead.
3. **Saliency-Guided Aggregation**: The server aggregates selected client updates using normalized saliency weights $R_k / \sum_{j \in S_k} R_j$, consistently outperforming state-of-the-art FL baselines, especially under severe non-IID heterogeneity ($\alpha \in \{0.05, 0.1\}$).

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Architecture of Guided Encoder in FedSLS">
</p>

### Visual Fidelity of Saliency Latent Variables

Compared with conventional downsampling encoders (`FedSL` with $f \in \{2, 4, 8\}$), Guided BackPropagation preserves fine-grained object contours and structural details while discarding redundant background noise, leading to substantially stronger aggregation weights under severe non-IID distributions.

<p align="center">
  <img src="assets/saliency_comparison.png" width="100%" alt="Comparison between original images, saliency latent variables, and vanilla downsampled latent variables">
</p>

---

## 📊 Main Results

### Non-IID Benchmarks (Table 1)

Evaluated with 100 clients ($C = 0.1$, 10 clients per round, local epochs $E = 10$, $\text{lr} = 0.01$, ResNet-18 on CIFAR-10/100 & CINIC-10 for $R = 2000$ rounds, ResNet-50 on Tiny-ImageNet for $R = 1000$ rounds) across Dirichlet heterogeneity $\alpha \in \{0.5, 0.1, 0.05\}$.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3" align="center">CIFAR-10</th>
      <th colspan="3" align="center">CIFAR-100</th>
      <th colspan="3" align="center">CINIC-10</th>
      <th colspan="3" align="center">Tiny-ImageNet</th>
    </tr>
    <tr>
      <th align="center">&alpha;=0.5</th>
      <th align="center">&alpha;=0.1</th>
      <th align="center">&alpha;=0.05</th>
      <th align="center">&alpha;=0.5</th>
      <th align="center">&alpha;=0.1</th>
      <th align="center">&alpha;=0.05</th>
      <th align="center">&alpha;=0.5</th>
      <th align="center">&alpha;=0.1</th>
      <th align="center">&alpha;=0.05</th>
      <th align="center">&alpha;=0.5</th>
      <th align="center">&alpha;=0.1</th>
      <th align="center">&alpha;=0.05</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">FedAvg (AISTATS'17)</td>
      <td align="center">70.77<sub>&plusmn;0.1</sub></td>
      <td align="center">58.04<sub>&plusmn;1.0</sub></td>
      <td align="center">40.99<sub>&plusmn;2.0</sub></td>
      <td align="center">50.48<sub>&plusmn;0.5</sub></td>
      <td align="center">48.1<sub>&plusmn;0.5</sub></td>
      <td align="center">46.92<sub>&plusmn;0.5</sub></td>
      <td align="center">59.62<sub>&plusmn;1.5</sub></td>
      <td align="center">40.04<sub>&plusmn;1.0</sub></td>
      <td align="center">32.48<sub>&plusmn;1.0</sub></td>
      <td align="center">59.78<sub>&plusmn;0.5</sub></td>
      <td align="center">57.66<sub>&plusmn;0.5</sub></td>
      <td align="center">56.19<sub>&plusmn;0.5</sub></td>
    </tr>
    <tr>
      <td align="left">SCAFFOLD (ICML'20)</td>
      <td align="center">74.35<sub>&plusmn;0.8</sub></td>
      <td align="center">62.93<sub>&plusmn;1.8</sub></td>
      <td align="center">45.83<sub>&plusmn;1.4</sub></td>
      <td align="center">50.3<sub>&plusmn;0.7</sub></td>
      <td align="center">48.55<sub>&plusmn;0.2</sub></td>
      <td align="center">45.4<sub>&plusmn;0.8</sub></td>
      <td align="center">58.44<sub>&plusmn;0.6</sub></td>
      <td align="center">41.23<sub>&plusmn;1.1</sub></td>
      <td align="center">32.86<sub>&plusmn;1.5</sub></td>
      <td align="center">60.89<sub>&plusmn;0.5</sub></td>
      <td align="center">58.71<sub>&plusmn;0.3</sub></td>
      <td align="center">57.08<sub>&plusmn;0.2</sub></td>
    </tr>
    <tr>
      <td align="left">FedProx (MLSys'20)</td>
      <td align="center">73.64<sub>&plusmn;2.7</sub></td>
      <td align="center">61.22<sub>&plusmn;0.3</sub></td>
      <td align="center">41.64<sub>&plusmn;1.5</sub></td>
      <td align="center">50.17<sub>&plusmn;1.3</sub></td>
      <td align="center">48.73<sub>&plusmn;0.4</sub></td>
      <td align="center">46.41<sub>&plusmn;0.3</sub></td>
      <td align="center">59.81<sub>&plusmn;0.9</sub></td>
      <td align="center">40.64<sub>&plusmn;2.7</sub></td>
      <td align="center">33.97<sub>&plusmn;1.2</sub></td>
      <td align="center">60.20<sub>&plusmn;0.1</sub></td>
      <td align="center">59.66<sub>&plusmn;0.4</sub></td>
      <td align="center">57.16<sub>&plusmn;0.3</sub></td>
    </tr>
    <tr>
      <td align="left">MOON (CVPR'21)</td>
      <td align="center">77.02<sub>&plusmn;0.8</sub></td>
      <td align="center">62.79<sub>&plusmn;1.7</sub></td>
      <td align="center">55.64<sub>&plusmn;2.4</sub></td>
      <td align="center">50.63<sub>&plusmn;1.4</sub></td>
      <td align="center">48.62<sub>&plusmn;0.2</sub></td>
      <td align="center">45.48<sub>&plusmn;0.3</sub></td>
      <td align="center">62.91<sub>&plusmn;1.3</sub></td>
      <td align="center">41.86<sub>&plusmn;1.1</sub></td>
      <td align="center">40.54<sub>&plusmn;1.3</sub></td>
      <td align="center">61.31<sub>&plusmn;0.9</sub></td>
      <td align="center">60.75<sub>&plusmn;0.6</sub></td>
      <td align="center">59.21<sub>&plusmn;0.4</sub></td>
    </tr>
    <tr>
      <td align="left">FedDyn (ICLR'21)</td>
      <td align="center">76.19<sub>&plusmn;1.2</sub></td>
      <td align="center">64.77<sub>&plusmn;1.2</sub></td>
      <td align="center">55.06<sub>&plusmn;1.3</sub></td>
      <td align="center">51.28<sub>&plusmn;0.3</sub></td>
      <td align="center">48.93<sub>&plusmn;0.4</sub></td>
      <td align="center">46.25<sub>&plusmn;0.7</sub></td>
      <td align="center">62.39<sub>&plusmn;1.2</sub></td>
      <td align="center">40.89<sub>&plusmn;1.0</sub></td>
      <td align="center">41.61<sub>&plusmn;0.8</sub></td>
      <td align="center">60.22<sub>&plusmn;0.9</sub></td>
      <td align="center">61.06<sub>&plusmn;0.7</sub></td>
      <td align="center"><b>59.68</b><sub>&plusmn;0.2</sub></td>
    </tr>
    <tr>
      <td align="left">FedDecorr (ICLR'23)</td>
      <td align="center">75.79<sub>&plusmn;0.4</sub></td>
      <td align="center">65.89<sub>&plusmn;2.5</sub></td>
      <td align="center">57.18<sub>&plusmn;2.1</sub></td>
      <td align="center">51.88<sub>&plusmn;1.2</sub></td>
      <td align="center">48.19<sub>&plusmn;0.6</sub></td>
      <td align="center">46.12<sub>&plusmn;0.1</sub></td>
      <td align="center">61.49<sub>&plusmn;2.0</sub></td>
      <td align="center">39.23<sub>&plusmn;1.4</sub></td>
      <td align="center">38.06<sub>&plusmn;0.9</sub></td>
      <td align="center">60.86<sub>&plusmn;0.27</sub></td>
      <td align="center">60.01<sub>&plusmn;0.5</sub></td>
      <td align="center">58.29<sub>&plusmn;0.18</sub></td>
    </tr>
    <tr>
      <td align="left">FedAU (ICLR'24)</td>
      <td align="center">74.91<sub>&plusmn;0.6</sub></td>
      <td align="center">60.04<sub>&plusmn;1.8</sub></td>
      <td align="center">49.24<sub>&plusmn;3.8</sub></td>
      <td align="center">51.49<sub>&plusmn;1.5</sub></td>
      <td align="center">46.5<sub>&plusmn;1.5</sub></td>
      <td align="center">47.08<sub>&plusmn;1.5</sub></td>
      <td align="center">59.96<sub>&plusmn;1.0</sub></td>
      <td align="center">38.96<sub>&plusmn;1.0</sub></td>
      <td align="center">33.04<sub>&plusmn;1.0</sub></td>
      <td align="center">61.09<sub>&plusmn;0.4</sub></td>
      <td align="center">59.81<sub>&plusmn;0.4</sub></td>
      <td align="center">57.43<sub>&plusmn;0.6</sub></td>
    </tr>
    <tr>
      <td align="left"><b>FedSLS (Ours)</b></td>
      <td align="center"><b>82.67</b><sub>&plusmn;0.2</sub></td>
      <td align="center"><b>70.51</b><sub>&plusmn;3.6</sub></td>
      <td align="center"><b>63.43</b><sub>&plusmn;3.6</sub></td>
      <td align="center"><b>52.44</b><sub>&plusmn;1.5</sub></td>
      <td align="center"><b>49.6</b><sub>&plusmn;0.5</sub></td>
      <td align="center"><b>47.79</b><sub>&plusmn;1.5</sub></td>
      <td align="center">65.43<sub>&plusmn;2.5</sub></td>
      <td align="center"><b>44.79</b><sub>&plusmn;2.6</sub></td>
      <td align="center"><b>43.22</b><sub>&plusmn;2.6</sub></td>
      <td align="center"><b>62.73</b><sub>&plusmn;0.5</sub></td>
      <td align="center"><b>61.47</b><sub>&plusmn;0.5</sub></td>
      <td align="center">59.49<sub>&plusmn;0.5</sub></td>
    </tr>
    <tr>
      <td align="left">FedSL (<i>f</i>=2)</td>
      <td align="center">79.86<sub>&plusmn;0.3</sub></td>
      <td align="center">64.97<sub>&plusmn;0.5</sub></td>
      <td align="center">38.59<sub>&plusmn;0.7</sub></td>
      <td align="center">51.64<sub>&plusmn;0.3</sub></td>
      <td align="center">49.4<sub>&plusmn;0.3</sub></td>
      <td align="center">46.25<sub>&plusmn;0.3</sub></td>
      <td align="center">69.48<sub>&plusmn;0.2</sub></td>
      <td align="center">40.15<sub>&plusmn;1.4</sub></td>
      <td align="center">30.87<sub>&plusmn;2.5</sub></td>
      <td align="center">61.68<sub>&plusmn;0.2</sub></td>
      <td align="center">59.33<sub>&plusmn;0.3</sub></td>
      <td align="center">57.34<sub>&plusmn;0.8</sub></td>
    </tr>
    <tr>
      <td align="left">FedSL (<i>f</i>=4)</td>
      <td align="center">81.65<sub>&plusmn;0.3</sub></td>
      <td align="center">48.91<sub>&plusmn;0.8</sub></td>
      <td align="center">38.44<sub>&plusmn;0.4</sub></td>
      <td align="center">52.19<sub>&plusmn;0.5</sub></td>
      <td align="center">48.52<sub>&plusmn;0.5</sub></td>
      <td align="center">42.98<sub>&plusmn;0.5</sub></td>
      <td align="center"><b>69.54</b><sub>&plusmn;0.8</sub></td>
      <td align="center">42.27<sub>&plusmn;1.4</sub></td>
      <td align="center">31.35<sub>&plusmn;1.9</sub></td>
      <td align="center">61.65<sub>&plusmn;0.2</sub></td>
      <td align="center">59.28<sub>&plusmn;0.6</sub></td>
      <td align="center">58.00<sub>&plusmn;0.3</sub></td>
    </tr>
    <tr>
      <td align="left">FedSL (<i>f</i>=8)</td>
      <td align="center">82.31<sub>&plusmn;0.2</sub></td>
      <td align="center">56.98<sub>&plusmn;0.4</sub></td>
      <td align="center">50.65<sub>&plusmn;0.4</sub></td>
      <td align="center">51.28<sub>&plusmn;0.2</sub></td>
      <td align="center">48.94<sub>&plusmn;0.3</sub></td>
      <td align="center">45.13<sub>&plusmn;0.4</sub></td>
      <td align="center">64.96<sub>&plusmn;0.2</sub></td>
      <td align="center">42.52<sub>&plusmn;1.6</sub></td>
      <td align="center">37.84<sub>&plusmn;1.1</sub></td>
      <td align="center">61.37<sub>&plusmn;0.2</sub></td>
      <td align="center">59.06<sub>&plusmn;0.3</sub></td>
      <td align="center">56.85<sub>&plusmn;0.4</sub></td>
    </tr>
  </tbody>
</table>

### Client Participation Study (Table 2)

Accuracy under different client participation counts $S \in \{5, 50\}$ out of $K = 100$ clients per round.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="2" align="center">CIFAR-10</th>
      <th colspan="2" align="center">CIFAR-100</th>
      <th colspan="2" align="center">Tiny-ImageNet</th>
    </tr>
    <tr>
      <th align="center"><i>S</i> = 5</th>
      <th align="center"><i>S</i> = 50</th>
      <th align="center"><i>S</i> = 5</th>
      <th align="center"><i>S</i> = 50</th>
      <th align="center"><i>S</i> = 5</th>
      <th align="center"><i>S</i> = 50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">FedAvg</td>
      <td align="center">56.53<sub>&plusmn;0.5</sub></td>
      <td align="center">67.27<sub>&plusmn;0.3</sub></td>
      <td align="center">46.72<sub>&plusmn;0.8</sub></td>
      <td align="center">50.47<sub>&plusmn;1.1</sub></td>
      <td align="center">54.89<sub>&plusmn;0.6</sub></td>
      <td align="center">59.43<sub>&plusmn;0.5</sub></td>
    </tr>
    <tr>
      <td align="left">FedDyn</td>
      <td align="center">59.84<sub>&plusmn;0.5</sub></td>
      <td align="center">69.34<sub>&plusmn;0.4</sub></td>
      <td align="center">47.19<sub>&plusmn;0.7</sub></td>
      <td align="center">51.48<sub>&plusmn;1.2</sub></td>
      <td align="center">55.18<sub>&plusmn;0.7</sub></td>
      <td align="center">60.68<sub>&plusmn;0.4</sub></td>
    </tr>
    <tr>
      <td align="left">FedAU</td>
      <td align="center">62.27<sub>&plusmn;0.6</sub></td>
      <td align="center">67.08<sub>&plusmn;0.4</sub></td>
      <td align="center">48.01<sub>&plusmn;0.2</sub></td>
      <td align="center">51.38<sub>&plusmn;1.0</sub></td>
      <td align="center">58.52<sub>&plusmn;0.3</sub></td>
      <td align="center">59.76<sub>&plusmn;0.8</sub></td>
    </tr>
    <tr>
      <td align="left"><b>FedSLS (Ours)</b></td>
      <td align="center"><b>69.36</b><sub>&plusmn;0.8</sub></td>
      <td align="center"><b>75.22</b><sub>&plusmn;0.2</sub></td>
      <td align="center"><b>48.68</b><sub>&plusmn;0.5</sub></td>
      <td align="center"><b>53.34</b><sub>&plusmn;1.0</sub></td>
      <td align="center"><b>60.08</b><sub>&plusmn;0.7</sub></td>
      <td align="center"><b>62.39</b><sub>&plusmn;0.4</sub></td>
    </tr>
  </tbody>
</table>

---

## 📂 Repository Structure

```text
FedSLS-pytorch/
├── assets/
│   ├── framework.png             # Guided Encoder & Saliency Embedding overview (Fig. 1)
│   └── saliency_comparison.png   # Saliency vs. vanilla latent variable comparison (Fig. 3)
├── configs/
│   ├── cifar10.yaml              # Preset config for CIFAR-10 (ResNet-18)
│   ├── cifar100.yaml             # Preset config for CIFAR-100 (ResNet-18)
│   ├── cinic10.yaml              # Preset config for CINIC-10 (ResNet-18)
│   └── tiny_imagenet.yaml        # Preset config for Tiny-ImageNet (ResNet-50)
├── src/
│   ├── __init__.py
│   ├── client.py                 # Client local SGD, Guided BackPropagation & FedSL encoders
│   ├── models.py                 # Model factory (ResNet-18/50, CNNs) & downsampling encoders
│   ├── server.py                 # Federated server, saliency-weighted aggregation & evaluation
│   └── utils.py                  # Seeding, Dirichlet-alpha partitioning & dataset loaders
├── config.yaml                   # Default configuration
├── main.py                       # CLI training & evaluation entry point
├── requirements.txt              # Python dependencies
└── LICENSE
```

---

## ⚙️ Installation

```bash
git clone https://github.com/hywhyw111/FedSLS-pytorch.git
cd FedSLS-pytorch

conda create -n fedsls python=3.10 -y
conda activate fedsls
pip install -r requirements.txt
```

---

## 📦 Dataset Preparation

- **CIFAR-10 / CIFAR-100**: Automatically downloaded by `torchvision` into `--data_path` (default `./data`).
- **CINIC-10**: Download [CINIC-10](https://github.com/BayesWatch/cinic-10) and extract it under `./data/cinic-10/` (`train/` and `test/`).
- **Tiny-ImageNet**: Download `tiny-imagenet-200` and extract it under `./data/tiny-imagenet-200/` (`train/` and `val/`). Both standard `val/val_annotations.txt` + `val/images/` and pre-split `ImageFolder` layouts are supported automatically.

---

## 🚀 Usage

### Run FedSLS (Default: CIFAR-10, $\alpha=0.05$)

```bash
python main.py --config config.yaml
```

### Run Preset Benchmarks

```bash
# CIFAR-10 (ResNet-18)
python main.py --config configs/cifar10.yaml --alpha 0.05

# CIFAR-100 (ResNet-18)
python main.py --config configs/cifar100.yaml --alpha 0.1

# CINIC-10 (ResNet-18)
python main.py --config configs/cinic10.yaml --alpha 0.05

# Tiny-ImageNet (ResNet-50)
python main.py --config configs/tiny_imagenet.yaml --alpha 0.05
```

### Baselines & Ablations (`FedAvg`, `FedSL`, Participation Ratio)

```bash
# FedAvg baseline
python main.py --config configs/cifar10.yaml --algorithm fedavg --alpha 0.05

# FedSL ablation with vanilla downsampling encoder (f in {2, 4, 8})
python main.py --config configs/cifar10.yaml --algorithm fedls --f 2 --alpha 0.05

# Varying client participation (e.g., S=5 or S=50 out of K=100)
python main.py --config configs/cifar10.yaml --fraction 0.05
python main.py --config configs/cifar10.yaml --fraction 0.50
```

### Monitor Training with TensorBoard

```bash
tensorboard --logdir ./logs
```

<details>
<summary><b>Key Configuration Options</b></summary>

| Parameter | Config Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `--algorithm` | `fed_config.algorithm` | `fedsls` | Aggregation method (`fedsls`, `fedavg`, `fedls`) |
| `--dataset` | `data_config.dataset_name` | `CIFAR10` | Target dataset (`CIFAR10`, `CIFAR100`, `CINIC10`, `TINY-IMAGENET`) |
| `--model` | `model_config.name` | `resnet18` | Backbone architecture (`resnet18`, `resnet50`, `cnn2`) |
| `--alpha` | `fed_config.alpha` | `0.05` | Dirichlet non-IID concentration parameter $\alpha$ |
| `--tau` | `fed_config.tau` | `0.5` | Layer decay coefficient $\tau$ in $w_l = \tau^{l-1}$ |
| `--num_clients` | `fed_config.K` | `100` | Total number of federated clients |
| `--fraction` | `fed_config.C` | `0.1` | Fraction of clients sampled per communication round |
| `--rounds` | `fed_config.R` | `2000` | Global communication rounds $R$ |
| `--local_epochs` | `fed_config.E` | `10` | Local SGD epochs per communication round |
| `--adapt_epochs` | `fed_config.adapt_epochs` | `5` | Local task-adaptation epochs before GBP saliency embedding |
| `--batch_size` | `fed_config.B` | `64` | Mini-batch size |
| `--lr` | `optim_config.lr` | `0.01` | Local SGD learning rate |
| `--f` | `fed_config.f` | `2` | Downsampling factor for `fedls` ablation (`2`, `4`, `8`) |

</details>

---

## 📝 Citation

If you find this work helpful in your research, please consider citing our ACM MM 2024 paper:

```bibtex
@inproceedings{wang2024fedsls,
  author    = {Wang, Hengyi and Xie, Weiying and Ma, Jitao and Li, Daixun and Li, Yunsong},
  title     = {{FedSLS}: Exploring Federated Aggregation in Saliency Latent Space},
  booktitle = {Proceedings of the 32nd ACM International Conference on Multimedia (MM '24)},
  year      = {2024},
  pages     = {7182--7190},
  publisher = {ACM},
  address   = {New York, NY, USA},
  doi       = {10.1145/3664647.3681278}
}
```

**ACM Reference Format:**
> Hengyi Wang, Weiying Xie, Jitao Ma, Daixun Li, and Yunsong Li. 2024. FedSLS: Exploring Federated Aggregation in Saliency Latent Space. In *Proceedings of the 32nd ACM International Conference on Multimedia (MM '24)*, October 28–November 1, 2024, Melbourne, VIC, Australia. ACM, New York, NY, USA, 9 pages. https://doi.org/10.1145/3664647.3681278

---

## 🙏 Acknowledgements

This project builds upon the PyTorch federated learning template from [Federated-Averaging-PyTorch](https://github.com/vaseline555/Federated-Averaging-PyTorch).

---

## 📄 License

This project is released under the [MIT License](LICENSE).
