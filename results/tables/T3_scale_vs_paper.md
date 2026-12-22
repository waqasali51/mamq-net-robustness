Pixel-F1 under rescaling, as in the paper's Table 13 (Avg = mean of the five factors, ×1 included). Caution: the paper does not state its rescaling procedure; ours resizes by the factor (bilinear) before the standard 512 resize. Our ×0.5 scores exceed the full-scale paper model, so the two procedures evidently differ, and these rows are not compared with the paper.

| Model | CASIAv1 0.5 | CASIAv1 0.75 | CASIAv1 1 | CASIAv1 1.25 | CASIAv1 1.5 | CASIAv1 Avg | Columbia 0.5 | Columbia 0.75 | Columbia 1 | Columbia 1.25 | Columbia 1.5 | Columbia Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAMQ-Net, paper (full scale) | 0.421 | 0.745 | 0.873 | 0.814 | 0.722 | 0.715 | 0.531 | 0.892 | 0.939 | 0.894 | 0.822 | 0.816 |
| A  Baseline (faithful) | 0.642 | 0.690 | 0.729 | 0.713 | 0.717 | 0.698 | 0.802 | 0.879 | 0.909 | 0.899 | 0.901 | 0.878 |
| B  + degradation training | 0.663 | 0.710 | 0.748 | 0.737 | 0.742 | 0.720 | 0.680 | 0.750 | 0.790 | 0.771 | 0.783 | 0.755 |
| C0 + paired views, no consistency (control) | 0.674 | 0.716 | 0.736 | 0.733 | 0.735 | 0.719 | 0.702 | 0.754 | 0.776 | 0.769 | 0.774 | 0.755 |
| C  + query consistency | 0.605 | 0.649 | 0.672 | 0.667 | 0.669 | 0.652 | 0.618 | 0.652 | 0.678 | 0.669 | 0.673 | 0.658 |
| D  + DQT-FiLM | 0.662 | 0.710 | 0.742 | 0.732 | 0.734 | 0.716 | 0.702 | 0.765 | 0.816 | 0.803 | 0.807 | 0.779 |
