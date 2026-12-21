Change in pixel-F1 relative to A (per-image paired differences; 95% bootstrap CI; win rate = share of images where the variant beats A; ties, often both 0, make up the rest). Bold: CI excludes 0. CIs cover test-set sampling only; with a single training seed, run-to-run variance is not included.

**CASIAv1**

| Condition | A | ΔB [95% CI] (win %) |
|---|---:|---:|
| Clean | 0.729 | **+0.019 [+0.005, +0.033] (38%)** |
| JPEG (mean of 6) | 0.578 | **+0.064 [+0.052, +0.078] (59%)** |
| Blur (mean of 6) | 0.470 | **+0.024 [+0.013, +0.035] (52%)** |
| Noise (mean of 6) | 0.680 | **+0.045 [+0.032, +0.059] (48%)** |
| Rescale (mean of 4) | 0.690 | **+0.023 [+0.011, +0.034] (41%)** |
| Social ×0.75+QF70 (ours) | 0.337 | **+0.157 [+0.137, +0.179] (58%)** |
| Social ×0.5+QF50 (ours) | 0.154 | **+0.212 [+0.189, +0.237] (55%)** |

**Columbia**

| Condition | A | ΔB [95% CI] (win %) |
|---|---:|---:|
| Clean | 0.909 | **-0.119 [-0.159, -0.080] (19%)** |
| JPEG (mean of 6) | 0.766 | **-0.089 [-0.123, -0.054] (27%)** |
| Blur (mean of 6) | 0.644 | **-0.042 [-0.077, -0.006] (28%)** |
| Noise (mean of 6) | 0.861 | **-0.121 [-0.157, -0.086] (19%)** |
| Rescale (mean of 4) | 0.871 | **-0.124 [-0.162, -0.088] (18%)** |
| Social ×0.75+QF70 (ours) | 0.449 | +0.013 [-0.025, +0.054] (35%) |
| Social ×0.5+QF50 (ours) | 0.272 | **+0.048 [+0.001, +0.096] (34%)** |

**COVERAGE**

| Condition | A | ΔB [95% CI] (win %) |
|---|---:|---:|
| Clean | 0.254 | **-0.085 [-0.137, -0.034] (14%)** |
| JPEG (mean of 6) | 0.143 | +0.022 [-0.011, +0.057] (34%) |
| Blur (mean of 6) | 0.130 | **+0.055 [+0.020, +0.092] (50%)** |
| Noise (mean of 6) | 0.217 | -0.035 [-0.084, +0.012] (22%) |
| Rescale (mean of 4) | 0.186 | -0.039 [-0.085, +0.006] (24%) |
| Social ×0.75+QF70 (ours) | 0.140 | +0.018 [-0.031, +0.067] (26%) |
| Social ×0.5+QF50 (ours) | 0.176 | -0.003 [-0.054, +0.049] (29%) |
