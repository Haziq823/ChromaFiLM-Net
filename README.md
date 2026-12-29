# ChromaFiLM-Net

Official PyTorch implementation of **ChromaFiLM-Net: Scale-Invariant Beer–Lambert Unmixing and Bidirectional Cross-Chromatic FiLM with Calibrated Uncertainty for Estrogen and Progesterone Receptor Quantification**.

## Key Features
- **FP32 Scale-Invariant Beer–Lambert Unmixing Stem**: Adaptive per-patch white-point normalization ($I / I_{98}$), bounded learnable Ruifrok–Johnston stain matrix ($M = M_{\text{RJ}} + \Delta M$), and shared-energy self-normalization ($S = P_{90}(H_{\text{OD}} + \text{DAB}_{\text{OD}})$) to neutralize 6–9× cross-scanner optical density drift.
- **Decoupled Dual-Stream Encoders + Bidirectional Cross-Chromatic FiLM**: Isolates Hematoxylin/structural morphology (EfficientNet-B1/B0) from DAB chromogen physics (GroupNorm depthwise-separable encoder) with multi-scale bidirectional FiLM gating at strides 16 and 32.
- **Heteroscedastic Beta-NLL Uncertainty Head**: Joint SmoothL1 + Lin's CCC + Seitzer $\beta$-NLL ($\beta=0.5$) + physics regularization for uncertainty-guided clinical deferral.

## Benchmark Summary

| Cohort / Evaluation | ER (`EffB1`, 8.90M) | PR (`EffB0`, 6.40M) |
| :--- | :---: | :---: |
| **IHC4BC 5-Fold Patch MAE** | `3.81 ± 0.30%` | `1.76 ± 0.32%` |
| **IHC4BC Patient MAE / Lin's CCC** | `1.85%` / `0.9944` | `0.89%` / `0.9972` |
| **AIDPATH 0-Shot WSI AUC@1% / @10%** | `1.000` / `1.000` | `0.943` / `0.972` |
| **AIDPATH 0-Shot WSI MAE / CCC** | `27.91%` / `0.532` | `12.97%` / `0.858` |
| **Selective Deferral MAE (Top 10–20% Flagged)** | `2.77%` (`CCC 0.9927`) | `1.23%` (`CCC 0.9952`) |
| **1,000-Patch WSI CPU Time / Peak VRAM** | `0.74 min` / `585.2 MB` | `0.58 min` / `569.5 MB` |

## Requirements
```bash
pip install torch torchvision timm numpy pandas pillow scikit-learn tqdm
