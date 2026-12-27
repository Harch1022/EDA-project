# Multi-Modal GNN for Cross-Chip Timing Prediction and Physical Congestion Visualization

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![DGL](https://img.shields.io/badge/DGL-1.1+-008080)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A cross-chip Static Timing Analysis (STA) acceleration framework developed at **The Chinese University of Hong Kong (CUHK)**. It predicts Critical Path Length (CPL) and endpoint arrival times using a hybrid deep learning architecture that fuses **logical netlist topology**, **physical DEF layout coordinates**, and **bidirectional feature propagation**.

---

## Key Innovations

1. **Physical-Aware Graph Construction (`graph_builder.py`)**: Incorporates physical placement coordinates from DEF files and weights graph edges with **Exponentially Decaying Manhattan Distance**, capturing spatial layout effects on timing delay.
2. **Hybrid Multi-Modal Architecture**: Combines a **GNN** (logical topology), **CNN** (2D physical layout maps), and **BPN** (Bidirectional Propagation Network) for node-level timing feature propagation.
3. **NUIAT Differentiation Mechanism**: Attention-based temperature-scaled Softmax with real arrival times to guide BPN seed distribution under non-uniform input arrival times.
4. **Pairwise Ranking Loss for Cross-Chip Generalization**: Mitigates absolute delay scale differences across heterogeneous chip designs (e.g., Ibex vs. AES), focusing optimization on relative timing criticality (**Kendall's Tau = 0.496** cross-chip).
5. **Physical Congestion Visualization**: Projects predicted timing criticality back onto 2D chip layouts as interpretable heatmaps to highlight timing bottlenecks.

---

## Congestion Visualization Examples

| Ibex Design Heatmap | AES Design Heatmap |
| :---: | :---: |
| ![Ibex Heatmap](results/vis/heatmaps/ibex_heatmap.png) | ![AES Heatmap](results/vis/heatmaps/my_design_heatmap.png) |

---

## Quantitative Results

- **Single-Design Prediction**: Achieved $R^2 \approx 0.9294$ on fixed designs with teacher-pool conditioning.
- **Cross-Chip Generalization**: Generalized across heterogeneous designs (**Ibex + AES**) with **Kendall's Tau = 0.496**, significantly outperforming MSE-based baselines.

---

## Repository Structure

```text
EDA-project/
├── configs/                # YAML configurations for benchmarks, datasets, and models
├── data/                   # Benchmarks (Ibex, AES) and STA timing report paths
├── eda_flow/               # TCL/Shell scripts for synthesis and P&R
├── experiments/            # Automation scripts for multi-design execution
├── results/vis/heatmaps/   # Generated physical congestion heatmaps
├── src/
│   ├── dataset/            # Dataset construction and schema utilities
│   ├── eda_parser/         # Parsers for .v, .def, .lib, and timing reports
│   ├── features/           # Feature engineering (graph_builder.py, cnn_maps.py)
│   ├── labels/             # CPL label extraction and mapping
│   ├── models/             # GNN, CNN, BPN, and FusionRegressor architectures
│   ├── training/           # Training loops with CPL and Pairwise Ranking Loss
│   └── vis/                # Heatmap generation and visualization tools
├── tests/                  # Unit tests
└── requirements.txt        # Python dependencies
```

---

## Installation

Python 3.8+ is recommended:

```bash
pip install -r requirements.txt
```

Core dependencies: `PyTorch >= 2.0.1`, `DGL >= 1.1`, `NumPy`, `SciPy`, `Pandas`, `NetworkX`.

---

## Usage

1. **Data Preparation & EDA Flow** (synthesis and P&R for designs in `configs/benches.yaml`):
   ```bash
   python experiments/run_all_flows.py
   ```

2. **Model Training** (cross-chip timing prediction):
   ```bash
   python -m src.training.train_cpl --config configs/model.yaml
   ```

3. **Congestion Heatmap Visualization**:
   ```bash
   python src/vis/plot_heatmap.py
   ```

---

## License

This project is licensed under the [MIT License](./LICENSE).
