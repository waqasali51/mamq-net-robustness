Pixel-level F1 on clean test images (threshold 0.5, mean over tampered images), as in the paper's Table 1. Bold: best of our variants. Protocol-MVSS rows: IMDL-BenCo Table 3, same training set and evaluator.

| Model | Training data | Epochs | CASIAv1 | Columbia | COVERAGE | Avg |
|---|---|---:|---:|---:|---:|---:|
| MAMQ-Net, paper (Table 1) | Protocol-CAT, 826k images | 150 | 0.873 | 0.939 | 0.659 | 0.824 |
| TruFor (IMDL-BenCo, Protocol-MVSS) | CASIAv2, 5k images | 150 | 0.721 | 0.865 | 0.419 | 0.668 |
| IML-ViT (IMDL-BenCo, Protocol-MVSS) | CASIAv2, 5k images | 200 | 0.721 | 0.780 | 0.435 | 0.645 |
| CAT-Net (IMDL-BenCo, Protocol-MVSS) | CASIAv2, 5k images | 200 | 0.581 | 0.584 | 0.296 | 0.487 |
| MVSS-Net (IMDL-BenCo, Protocol-MVSS) | CASIAv2, 5k images | 200 | 0.534 | 0.386 | 0.259 | 0.393 |
| **A  Baseline (faithful)** (ours) | CASIAv2, 5k images | 15 | 0.729 | **0.909** | 0.254 | 0.630 |
| **B  + degradation training** (ours) | CASIAv2, 5k images | 15 | **0.748** | 0.790 | 0.169 | 0.569 |
| **C0 + paired views, no consistency (control)** (ours) | CASIAv2, 5k images | 15 | 0.736 | 0.776 | **0.271** | 0.595 |
| **C  + query consistency** (ours) | CASIAv2, 5k images | 15 | 0.672 | 0.678 | 0.159 | 0.503 |
| **D  + DQT-FiLM** (ours) | CASIAv2, 5k images | 15 | 0.742 | 0.816 | 0.163 | 0.574 |

AUC and IoU on clean images (paper: Table 1 AUC, Table 8 IoU).

| Model | CASIAv1 AUC | Columbia AUC | COVERAGE AUC | CASIAv1 IoU | Columbia IoU | COVERAGE IoU |
|---|---:|---:|---:|---:|---:|---:|
| MAMQ-Net, paper | 0.985 | 0.943 | 0.931 | 0.832 | 0.935 | 0.617 |
| A | 0.939 | 0.970 | 0.827 | 0.668 | 0.884 | 0.214 |
| B | 0.956 | 0.936 | 0.787 | 0.682 | 0.754 | 0.146 |
| C0 | 0.955 | 0.923 | 0.836 | 0.657 | 0.727 | 0.224 |
| C | 0.951 | 0.930 | 0.801 | 0.580 | 0.608 | 0.125 |
| D | 0.953 | 0.938 | 0.818 | 0.675 | 0.778 | 0.137 |
