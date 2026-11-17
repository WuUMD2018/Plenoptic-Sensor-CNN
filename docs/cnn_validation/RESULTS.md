# Measured CNN reconstruction results

Report status: **Complete**.

The trained network performs well on new phase samples at known hardware settings, but some unseen sensor designs fail strongly. No experimental superiority over the Wu papers is established.

## Held-out evaluation

| Evaluation set | Images | Mean circular RMSE (rad) | 95th percentile (rad) | Exact charge accuracy |
| --- | --- | --- | --- | --- |
| Seen hardware / new phase | 10,000 | 0.0529 | 0.1602 | 100.00% |
| Unseen hardware / in range | 2,000 | 0.2856 | 1.7683 | 90.45% |
| Unseen hardware / extrapolation | 2,000 | 0.5041 | 1.7495 | 85.55% |

Hardware generalization is limited: these are synthetic results, not a guarantee for arbitrary sensor settings or experimental data. The OOD splits include 10% pure-vortex/flat examples, while seen-hardware validation/test omit exact pure cases to avoid deterministic-image leakage. Thus seen-to-OOD changes also include a mixture-distribution change and do not isolate hardware alone.

- Unseen hardware / in range design 105: **23.6%** charge accuracy and **1.5249 rad** mean RMSE (250 cases).
- Unseen hardware / extrapolation design 205: **14.4%** charge accuracy and **1.6287 rad** mean RMSE (250 cases).

Circular RMSE uses one global circular-mean phase-offset alignment on the full 80×80 transmitted pupil and includes charge mistakes. It does not fit gain, tilt, sign or charge to the truth. Charge accuracy is a separate integer classification metric. The optional display similarity score is not a correlation or classification accuracy.

![Results by hardware design](hardware_generalization.png)

![Charge confusion matrices](charge_confusion.png)

## Data and training

Final dataset seed: `20261118`. train: 100,000, val: 10,000, test: 10,000, ood_interpolation: 2,000, ood_extrapolation: 2,000.
The network receives two camera channels plus eight physical calibration values. It predicts twenty non-piston Noll coefficients in radians and charge 0–6. Generating phase, charge, and requested phase amplitude are not network inputs. The field basis remains Gaussian amplitude with a smooth Zernike phase plus a centered ideal vortex; this is not unrestricted phase-map recovery.

The pilot search selected `residual` using only validation mean circular phase RMSE. Final training completed 80 epochs; checkpoint selection used epoch 80. Training time was 590.31 s on NVIDIA GeForce RTX 5090. Dataset generation, search and evaluation are additional costs.

| Pilot architecture | Validation mean RMSE (rad) | Parameters | Conv/Linear MFLOPs | Training time (s) |
| --- | --- | --- | --- | --- |
| tiny | 0.3368 | 295,479 | 16.432 | 8.70 |
| compact | 0.3113 | 689,211 | 96.506 | 13.53 |
| residual | 0.2656 | 1,354,699 | 208.303 | 14.35 |

Pilot scores use a separate smaller dataset and must not be compared directly to final held-out scores. Test and OOD evaluation were not used to tune the model after these results were inspected.

![Learning curves](learning_curves.png)

## Hardware-input ablation

| Evaluation set | Conditioned RMSE (rad) | No-hardware RMSE (rad) | Conditioned charge | No-hardware charge |
| --- | --- | --- | --- | --- |
| Seen hardware / new phase | 0.0529 | 0.0550 | 100.00% | 100.00% |
| Unseen hardware / in range | 0.2856 | 0.2830 | 90.45% | 90.80% |
| Unseen hardware / extrapolation | 0.5041 | 0.5834 | 85.55% | 83.00% |

Results are mixed. Conditioning lowers mean phase RMSE for seen hardware / new phase; unseen hardware / extrapolation. It raises mean phase RMSE for unseen hardware / in range. This single run does not establish a universal gain from hardware conditioning.

Both runs use the same architecture family and data splits; the ablation removes hardware inputs from both FiLM and the output head. This is one training run per condition, not a multi-seed significance test.

![Hardware-input ablation](hardware_ablation.png)

Ablation training completed 80 epochs in 467.98 s; validation selected epoch 79.

## Sampling and photon-noise checks

| Condition | Cases | Mean RMSE (rad) | 95th percentile (rad) | Charge accuracy |
| --- | --- | --- | --- | --- |
| noiseless_pupil80 | 35 | 0.0452 | 0.1252 | 100.00% |
| noiseless_pupil120 | 35 | 0.0469 | 0.1342 | 100.00% |
| poisson_1e6 | 35 | 0.0840 | 0.1848 | 100.00% |
| poisson_1e5 | 35 | 0.1751 | 0.2737 | 100.00% |

These are the same fixed 35 held-out cases, stratified by charge, not 35 independent cases per condition. Pupil refinement changes 80 to 120 samples while scoring on the 80-sample pupil; camera windows and spectral quadrature remain fixed. Poisson noise uses total expected photon counts, without read noise or detector calibration errors. This does not establish full convergence or experimental robustness.

![Sampling and photon-noise checks](robustness.png)

## Matched comparison with conventional implementations

Measured 14/14 deterministically selected cases. This is a small matched subset, separate from the large evaluation above. The same regenerated CPU float64 raw camera is supplied to every inverse; training/evaluation storage used float32-generated images. All methods use the same per-case intersection support and a fixed central exclusion; full individual-support metrics remain in the JSON.

| Method | Cases | Common RMSE (rad) | Coverage | Charge accuracy | Latency p50 / p95 (ms) | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| CNN CPU | 14 | 0.3507 | 99.5% | 85.71% | 3.949 / 4.523 | 0 |
| CNN GPU | 14 | 0.3507 | 99.5% | 85.71% | 2.940 / 5.629 | 0 |
| Coherent fit CPU | 14 | 1.65e-10 | 99.5% | 100.00% | 1628.502 / 8444.907 | 0 |
| Geometric cut CPU | 14 | 1.3764 | 99.5% | 35.71% | 86.959 / 102.856 | 0 |
| Global LMSE CPU | 14 | 1.5634 | 99.5% | 35.71% | 86.959 / 102.856 | 0 |

Single-image reconstruction only; excludes image generation, model/checkpoint loading, calibration and metric/export. CNN includes preprocessing/transfers/network/phase assembly, warmed once per geometry. CPU coherent templates 0-6 precomputed outside timer. Geometry times full diagnostic, BOTH global and cut solves; those rows share one timing. Geometric repeated once per case; coherent once per case. CNN repeats reported per case. GPU synchronized.

Benchmark environment: Windows-11-10.0.26200-SP0; processor `Intel(R) Core(TM) Ultra 9 285K`; PyTorch CPU threads 1; GPU `NVIDIA GeForce RTX 5090`. Device rows have different hardware and must not be read as an algorithm-only speedup. Original environment fields remain in [matched_benchmark.json](matched_benchmark.json).

Geometric charge is the continuous circulation estimate, rounded only for the integer column; it is not calculated from the global-LMSE phase. Out-of-range estimates are not clipped and unavailable predictions count against charge accuracy. The two geometric rows share gradients and one diagnostic run; their timings must not be added. Disconnected-support and convergence flags remain in the JSON.

On this matched subset, the coherent fit has lower phase error and the CNN has shorter measured latency. The coherent inverse fits the same optical model used to synthesize the camera, so its tiny residual measures in-model self-consistency, not experimental accuracy or uniqueness.

![Matched subset](matched_benchmark.png)

Coherent calibration outside the reconstruction timer generates seven zero-Zernike charge templates per geometry: median 40.208 ms, range 33.171–103.017 ms over 14 cases. OpticalModel setup and raw-camera generation are also excluded from reconstruction timings. The geometric benchmark uses no flat-reference subtraction.

CNN charge failures on this matched subset (CPU prediction when available):

| Case ID | Hardware | True charge | Predicted charge | Common RMSE (rad) | Softmax confidence |
| --- | --- | --- | --- | --- | --- |
| ood_interpolation:20261118300000003 | 105 | 4 | 3 | 1.7921 | 0.655762 |
| ood_interpolation:20261118300000007 | 105 | 5 | 3 | 1.8089 | 0.984023 |

Softmax confidence is not calibrated correctness; confidently wrong predictions are retained. The phase figures below use the first predeclared charge-4 case in each split, independent of error.

![Matched phase example, Seen hardware / new phase](phase_example_test.png)

![Matched phase example, Unseen hardware / in range](phase_example_ood_interpolation.png)

| Partial operation estimate | Median MFLOPs | Range MFLOPs | Excluded work |
| --- | --- | --- | --- |
| CNN Conv2d/Linear | 208.303 | Fixed per image | bias, normalization, activations, FiLM elementwise, pooling, preprocessing, phase synthesis |
| Geometric global + cut sparse matvecs | 106.887 | 87.800–136.032 | LSQR initialization/vector operations/norms/rotations, mapping/interpolation, smoothing, curl, circulation, sparse construction and all calibration |
| Coherent fit propagation | 23189.651 | 10162.563–183168.823 | optimizer and SVD/linear solves, geometric initializer, phase assembly/exponentials, derivative-field construction, image/Jacobian normalization, residuals and calibration |

## Computational cost and literature context

The CNN has **1,354,699 parameters**, **104,151,616 Conv2d/Linear MACs**, and **208,303,232 dominant real FLOPs** per batch-1 2×128×128 input, using two FLOPs per MAC. Excluded: bias, normalization, activations, FiLM elementwise, pooling, preprocessing, phase synthesis. This is an analytical layer count, not total application FLOPs or a hardware-counter measurement.

For the local geometric implementation, the recorded partial count is `4 × (2E + components) × LSQR iterations`, summed over both integrations. Coherent fitting counts actual scalar/derivative forward calls and estimates complex matrix products, FFTs, and pointwise propagation; optimizer/SVD, initialization, normalization and other operations are excluded. Total FLOPs for these numerical inverses are NR. Partial counts with different omissions are not exact total-cost ratios.

| Published experiment | Reported accuracy | Reported timing | FLOPs |
| --- | --- | --- | --- |
| [Wu et al. 2015](https://arxiv.org/pdf/1504.02503), Table 4 / PDF pp. 7, 9 | Seven DM modes: correlation 0.842–0.993; RMS 0.20–0.62 λ | 3.1 ms CPU algorithm; ≈13 ms control loop | NR |
| [Wu et al. 2016](https://doi.org/10.1364/OL.41.003169), Figs. 6–8 | Charge-4 plate: four jumps 2.10π, 2.01π, 2.18π, 2.05π; expected 2π | NR | NR |

NR means not reported. Historical experimental metrics and hardware differ from this synthetic benchmark: correlation, phase-jump accuracy and circular RMSE are distinct quantities. The paper-inspired pixel-to-gradient/branch-cut diagnostic is not an exact reproduction of the vortex experiment. The nonlinear coherent fit is a separate inverse method. Neither local result is evidence that the published experiment was outperformed.

## Evidence and reproduction

Dataset manifest SHA-256: `f38d3facb797c682a1e35ee6207f616c3c3093f5fcd0615bb744ee9d63d92743`. Dataset-content identifier: `8cd35733afed4c31e3e9c6dc005ada1da165f4505976ee276319b72cd570d326`. Evaluated checkpoint SHA-256: `86f7b5647544655dbabbea326db07635dcf94a85b7b02c1374f80c940453dd48`.

Run after training/evaluation and optional benchmark artifacts exist:

```sh
python -m plenoptic_studio.cnn.report --runs ../cnn-runs --dataset ../cnn-data/full-20261118 --output docs/cnn_validation
```

The script performs no inference and regenerates all numbers from saved evidence. It rejects mismatched dataset/checkpoint hashes, removes local absolute paths, separates large per-case rows into compressed CSV files, and marks missing runs as pending. [report_index.json](report_index.json) lists original source hashes and generated artifacts; [dataset_manifest.json](dataset_manifest.json), [evaluation_summary.json](evaluation_summary.json), and [final_training.json](final_training.json) preserve configuration and measured summaries.
