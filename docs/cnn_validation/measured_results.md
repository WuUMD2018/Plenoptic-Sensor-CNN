## Measured results

| Evaluation set | Images | Mean circular RMSE (rad) | 95th percentile (rad) | Exact charge accuracy |
| --- | --- | --- | --- | --- |
| Seen hardware / new phase | 10,000 | 0.0529 | 0.1602 | 100.00% |
| Unseen hardware / in range | 2,000 | 0.2856 | 1.7683 | 90.45% |
| Unseen hardware / extrapolation | 2,000 | 0.5041 | 1.7495 | 85.55% |

Hardware generalization is limited: these are synthetic results, not a guarantee for arbitrary sensor settings or experimental data. The OOD splits include 10% pure-vortex/flat examples, while seen-hardware validation/test omit exact pure cases to avoid deterministic-image leakage. Thus seen-to-OOD changes also include a mixture-distribution change and do not isolate hardware alone.

Unseen hardware / in range design 105: **23.6%** charge accuracy and **1.5249 rad** mean RMSE (250 cases). Unseen hardware / extrapolation design 205: **14.4%** charge accuracy and **1.6287 rad** mean RMSE (250 cases).

Selected residual CNN: 1,354,699 parameters; 208.303 million Conv/Linear FLOPs per image (2 FLOPs/MAC; preprocessing, normalization, activation and phase synthesis excluded). Measured latency, conventional-method comparisons, ablation, uncertainty and provenance are documented in [the reproducible results report](RESULTS.md).

![Hardware generalization](hardware_generalization.png)

Matched small comparison: 14/14 cases, on Intel(R) Core(TM) Ultra 9 285K and NVIDIA GeForce RTX 5090.

| Method | Common-pupil RMSE (rad) | Charge accuracy | Median / p95 latency (ms) |
| --- | --- | --- | --- |
| CNN CPU | 0.3507 | 85.71% | 3.949 / 4.523 |
| CNN GPU | 0.3507 | 85.71% | 2.940 / 5.629 |
| Coherent fit CPU | 1.65e-10 | 100.00% | 1628.502 / 8444.907 |
| Geometric cut CPU | 1.3764 | 35.71% | 86.959 / 102.856 |
| Global LMSE CPU | 1.5634 | 35.71% | 86.959 / 102.856 |

CNN times include preprocessing and phase synthesis after warmup. Coherent model calibration is outside the timer. Both geometric rows share one full diagnostic run (global plus branch-cut solves), so those times are not independent solve times. Their charge comes from measured-gradient circulation, not either reconstructed phase. All methods use the same common support; coverage and partial operation-count exclusions are in the report. Published-paper timing and accuracy use different hardware/metrics and are listed separately.

| Partial operation estimate | Median MFLOPs | Range MFLOPs | Excluded work |
| --- | --- | --- | --- |
| CNN Conv2d/Linear | 208.303 | Fixed per image | bias, normalization, activations, FiLM elementwise, pooling, preprocessing, phase synthesis |
| Geometric global + cut sparse matvecs | 106.887 | 87.800–136.032 | LSQR initialization/vector operations/norms/rotations, mapping/interpolation, smoothing, curl, circulation, sparse construction and all calibration |
| Coherent fit propagation | 23189.651 | 10162.563–183168.823 | optimizer and SVD/linear solves, geometric initializer, phase assembly/exponentials, derivative-field construction, image/Jacobian normalization, residuals and calibration |

These are partial analytical operation counts with different omissions, not exact total FLOPs or hardware counters. The coherent fit is more accurate on this matched synthetic subset; the CNN gives lower inference latency. No experimental superiority is claimed.

Results are mixed. Conditioning lowers mean phase RMSE for seen hardware / new phase; unseen hardware / extrapolation. It raises mean phase RMSE for unseen hardware / in range. This single run does not establish a universal gain from hardware conditioning. Only one training seed was tested per condition.
