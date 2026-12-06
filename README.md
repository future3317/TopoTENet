<div align="center">

# TopoTENet

**Topology-Aware $E(3)$-Equivariant Learning for Physically Consistent Piezoelectric Tensor Prediction**

[![Journal](https://img.shields.io/badge/npj%20Computational%20Materials-2026-006699?style=flat-square)](https://doi.org/10.1038/s41524-026-02331-3)
[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41524--026--02331--3-blue?style=flat-square)](https://doi.org/10.1038/s41524-026-02331-3)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

*Official implementation and pretrained weights for our paper published in **npj Computational Materials** (2026).*

</div>

---

> Accurate prediction of piezoelectric tensors in crystals remains challenging because valid responses must satisfy both continuous geometric symmetries and discrete crystallographic constraints under periodic boundary conditions. **TopoTENet** integrates explicit periodic-topology encoding from SLICES with topology-conditioned $E(3)$-equivariant message passing, followed by a deterministic point-group projection step that removes residual symmetry-forbidden components.

---

## Key Features

- **Complete SLICES Integration** — Full tokenization of all 27 periodic boundary categories
- **Topology-Conditioned $E(3)$-Equivariant Attention** — Learns to weight cross-boundary vs intra-cell edges via angular/cutoff modulation, attention bias, and FiLM gating
- **Deterministic Symmetry Enforcement** — Hard crystallographic constraints via point-group averaging
- **State-of-the-Art Performance** — MAE of **0.132 C/m²** and RMSE of **0.302 C/m²** on 369 test crystals spanning 79 space groups

---

## Architecture Overview

<p align="center">
  <img src="assets/model.png" width="75%" />
</p>

**TopoTENet** combines SLICES edge labels and space-group information with radial basis functions, spherical harmonics, and node features. The interaction block fuses topology with geometry through:

- Angular and cutoff modulation gated by topology
- Additive topological bias in attention logits
- MoE-gated key/value generation
- Edge-to-node FiLM modulation

The final output is passed through a point-group projection layer that guarantees exact crystallographic compatibility.

---

## Repository Structure

```text
TopoTENet/
├── TopoTENet.py                       # Main training script
├── predict.py                         # Inference script for CIF structures
├── network_classes.py                 # Equivariant network modules
├── symmetry.py                        # Point-group symmetry projection utilities
├── utils.py                           # Data loading and preprocessing utilities
├── generate_sllices_from_dataset.py   # Generate SLICES representations from crystal dataset
├── pretrained/
│   └── topotenet_piezo.pt             # Pretrained TopoTENet checkpoint
├── assets/                            # Paper figures and visualizations
│   ├── model.pdf
│   ├── model.png
│   ├── nature_level_performance.png
│   ├── projection_effects_single.png
│   ├── fig_attn.png
│   └── nature_case_panels_combined.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

```bash
git clone https://github.com/future3317/TopoTENet.git
cd TopoTENet
pip install -r requirements.txt
```

### Install SLICES

TopoTENet depends on the [SLICES](https://github.com/xiaohang007/SLICES.git) package for periodic-topology encoding. Please install it separately:

```bash
git clone https://github.com/xiaohang007/SLICES.git
cd SLICES/SLICES-3.1.0
pip install -e .
```

### Core Dependencies

- `torch`, `e3nn`
- `spglib`, `pymatgen`, `ase`
- `numpy`, `scipy`, `matplotlib`

---

## Usage

### 1. Quick Inference with Pretrained Weights

```bash
python predict.py --cif path/to/structure.cif --checkpoint pretrained/topotenet_piezo.pt
```

### 2. Prepare SLICES Representations

```bash
python generate_sllices_from_dataset.py
```

This script processes raw crystal structures (e.g., from the Materials Project) and generates SLICES token sequences used by TopoTENet.

### 3. Train TopoTENet

```bash
python TopoTENet.py
```

`TopoTENet.py` is the main training script. It uses the equivariant architecture in `network_classes.py`, symmetry projection in `symmetry.py`, and data utilities in `utils.py`.

### 4. Run Symmetry Projection

The symmetry projection utilities in `symmetry.py` can be imported directly to enforce point-group constraints on predicted tensors:

```python
from symmetry import apply_pointgroup_projection

projected_tensor = apply_pointgroup_projection(tensor, space_group_number, device)
```

---

## Main Results

<p align="center">
  <img src="assets/nature_level_performance.png" width="70%" />
</p>

| Method | MAE (C/m²) | RMSE (C/m²) |
| :--- | :---: | :---: |
| **TopoTENet (Ours)** | **0.132** | **0.302** |
| GMTNet | 0.158 | 0.335 |
| EATGNN | 0.141 | 0.391 |
| SEGNN | 0.172 | 0.405 |
| GoeCTP | 0.189 | 0.389 |
| MatTen | 0.189 | 0.495 |
| ALIGNN | 0.251 | 0.482 |

### Physical Consistency

- **Rotational equivariance**: Mean absolute error of $3.2 \times 10^{-6}$ C/m² across 1000 random rotations
- **Supercell invariance**: Mean absolute error of $2.1 \times 10^{-4}$ C/m² between unit cells and $2 \times 2 \times 2$ supercells
- **Symmetry projection**: Suppresses symmetry-forbidden tensor components by ~8 orders of magnitude

<p align="center">
  <img src="assets/projection_effects_single.png" width="60%" />
</p>

### Attention Analysis

TopoTENet selectively emphasizes specific periodic-topological contexts. Mixed boundary-crossing edges receive the highest attention weights, while the balance between intra-cell and cross-boundary contributions is material-dependent.

<p align="center">
  <img src="assets/fig_attn.png" width="85%" />
</p>

<p align="center">
  <img src="assets/nature_case_panels_combined.png" width="80%" />
</p>

---

## Citation

If you find this code or our pretrained weights useful in your research, please cite our paper:

**Cite this article**

> Liu, R., Yu, J., Ji, Y. et al. Topology-aware E(3)-equivariant learning for physically consistent piezoelectric tensor prediction. *npj Comput Mater* (2026). https://doi.org/10.1038/s41524-026-02331-3

```bibtex
@article{liu2026topotenet,
  title={Topology-aware E(3)-equivariant learning for physically consistent piezoelectric tensor prediction},
  author={Liu, Ruihan and Yu, Jianbo and Ji, Yu and Ruan, Hang and Yang, Xiaofeng},
  journal={npj Computational Materials},
  year={2026},
  doi={10.1038/s41524-026-02331-3},
  url={https://doi.org/10.1038/s41524-026-02331-3}
}
```

---

## Acknowledgements

- **SLICES** — Periodic crystal topology encoding is built upon [SLICES](https://github.com/xiaohang007/SLICES.git) (Xiao, H., Li, R., Shi, X., Chen, Y., Zhu, L., Chen, X., & Wang, L., *Nature Communications* **14**, 7027, 2023).
- Crystal structures and piezoelectric tensor data were obtained from the [Materials Project](https://materialsproject.org/).

---

## License

This project is released under the [MIT License](LICENSE).
