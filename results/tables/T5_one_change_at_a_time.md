Effect of each change on its own: per-image paired difference in pixel-F1 between two variants that differ only in that change (95% bootstrap CI). Bold: CI excludes 0. Single training seed; CIs cover test-set sampling only. C0 (the control that separates the paired view from the loss) is still running, so C is compared with B, and that difference combines both.

**CASIAv1**

| Condition | B − A (degradation training) | C − B (paired view + loss) |
|---|---:|---:|
| Clean | **+0.019 [+0.005, +0.033]** | **−0.076 [−0.089, −0.062]** |
| JPEG (mean of 6) | **+0.064 [+0.052, +0.078]** | **−0.060 [−0.073, −0.047]** |
| Blur (mean of 6) | **+0.024 [+0.013, +0.035]** | −0.008 [−0.020, +0.005] |
| Noise (mean of 6) | **+0.045 [+0.032, +0.059]** | **−0.072 [−0.087, −0.058]** |
| Rescale (mean of 4) | **+0.023 [+0.011, +0.034]** | **−0.065 [−0.078, −0.053]** |
| Social ×0.75+QF70 (ours) | **+0.157 [+0.137, +0.179]** | **+0.017 [+0.000, +0.035]** |
| Social ×0.5+QF50 (ours) | **+0.212 [+0.189, +0.237]** | **+0.055 [+0.038, +0.072]** |

**Columbia**

| Condition | B − A (degradation training) | C − B (paired view + loss) |
|---|---:|---:|
| Clean | **−0.119 [−0.159, −0.080]** | **−0.112 [−0.158, −0.067]** |
| JPEG (mean of 6) | **−0.089 [−0.123, −0.054]** | **−0.070 [−0.106, −0.035]** |
| Blur (mean of 6) | **−0.042 [−0.077, −0.006]** | **−0.043 [−0.079, −0.007]** |
| Noise (mean of 6) | **−0.121 [−0.157, −0.086]** | **−0.105 [−0.147, −0.063]** |
| Rescale (mean of 4) | **−0.124 [−0.162, −0.088]** | **−0.093 [−0.135, −0.050]** |
| Social ×0.75+QF70 (ours) | +0.013 [−0.025, +0.054] | −0.013 [−0.057, +0.030] |
| Social ×0.5+QF50 (ours) | **+0.048 [+0.001, +0.096]** | +0.017 [−0.024, +0.059] |

**COVERAGE**

| Condition | B − A (degradation training) | C − B (paired view + loss) |
|---|---:|---:|
| Clean | **−0.085 [−0.137, −0.034]** | −0.010 [−0.059, +0.037] |
| JPEG (mean of 6) | +0.022 [−0.011, +0.057] | −0.025 [−0.062, +0.012] |
| Blur (mean of 6) | **+0.055 [+0.020, +0.092]** | +0.013 [−0.028, +0.052] |
| Noise (mean of 6) | −0.035 [−0.084, +0.012] | −0.041 [−0.094, +0.007] |
| Rescale (mean of 4) | −0.039 [−0.085, +0.006] | +0.019 [−0.019, +0.057] |
| Social ×0.75+QF70 (ours) | +0.018 [−0.031, +0.067] | −0.019 [−0.063, +0.026] |
| Social ×0.5+QF50 (ours) | −0.003 [−0.054, +0.049] | −0.012 [−0.047, +0.024] |
