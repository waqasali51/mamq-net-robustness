DQT-FiLM after training (D_dqtfilm): scale (gamma) and shift (beta) applied to the noise features, averaged over channels for no JPEG, QF 100, QF 90, QF 80, QF 70, QF 60, QF 50. Features are multiplied by 1 + gamma.

| Level | channels | mean abs gamma | max abs gamma | mean abs beta | change across JPEG qualities (std of gamma) |
|---|---:|---:|---:|---:|---:|
| MNFM output | 3 | 0.0056 | 0.0128 | 0.0057 | 0.0025 |
| noise stage 1 | 64 | 0.0051 | 0.0277 | 0.0047 | 0.0022 |
| noise stage 2 | 128 | 0.0051 | 0.0319 | 0.0024 | 0.0013 |
| noise stage 3 | 320 | 0.0081 | 0.0320 | 0.0068 | 0.0022 |
| noise stage 4 | 512 | 0.0045 | 0.0293 | 0.0042 | 0.0014 |
