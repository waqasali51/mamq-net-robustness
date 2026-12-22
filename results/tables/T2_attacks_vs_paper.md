Average pixel-F1 over the paper's attack levels (JPEG QF 100–50, blur k 3–23, noise var 3–23), as in the paper's Tables 11–12; in brackets, retention = attacked F1 / clean F1.

| Model | CASIAv1 JPEG | CASIAv1 Blur | CASIAv1 Noise | Columbia JPEG | Columbia Blur | Columbia Noise | COVERAGE JPEG | COVERAGE Blur | COVERAGE Noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAMQ-Net, paper (full scale) | 0.803 (0.92) | 0.643 (0.74) | 0.805 (0.92) | 0.914 (0.97) | 0.907 (0.97) | 0.909 (0.97) | 0.548 (0.83) | 0.370 (0.56) | 0.612 (0.93) |
| A  Baseline (faithful) | 0.578 (0.79) | 0.470 (0.65) | 0.680 (0.93) | 0.766 (0.84) | 0.644 (0.71) | 0.861 (0.95) | 0.143 (0.56) | 0.130 (0.51) | 0.217 (0.85) |
| B  + degradation training | 0.643 (0.86) | 0.495 (0.66) | 0.725 (0.97) | 0.677 (0.86) | 0.602 (0.76) | 0.740 (0.94) | 0.166 (0.98) | 0.184 (1.09) | 0.182 (1.07) |
| C0 + paired views, no consistency (control) | 0.655 (0.89) | 0.548 (0.74) | 0.712 (0.97) | 0.668 (0.86) | 0.557 (0.72) | 0.754 (0.97) | 0.223 (0.82) | 0.246 (0.91) | 0.246 (0.91) |
| C  + query consistency | 0.583 (0.87) | 0.487 (0.72) | 0.653 (0.97) | 0.606 (0.89) | 0.559 (0.83) | 0.635 (0.94) | 0.141 (0.88) | 0.198 (1.24) | 0.140 (0.88) |
| D  + DQT-FiLM | 0.642 (0.86) | 0.500 (0.67) | 0.711 (0.96) | 0.671 (0.82) | 0.614 (0.75) | 0.786 (0.96) | 0.162 (0.99) | 0.183 (1.12) | 0.171 (1.05) |
