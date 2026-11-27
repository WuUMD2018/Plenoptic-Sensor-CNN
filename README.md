![Plenoptic Studio CNN — Ink edition](docs/ink_header.svg)

# Plenoptic Sensor CNN — Python Wavefront Reconstruction

**Plenoptic Studio CNN** is an open-source Python application for plenoptic wavefront sensing and reconstruction with a trained convolutional neural network (CNN). Its desktop GUI reconstructs a Gaussian beam's vortex charge and Zernike phase from a plenoptic camera image and known optical calibration. It retains the optical controls, phase composer, and six-charge/21-mode validation workflows from [Plenoptic Studio](https://github.com/WuUMD2018/Plenoptic-Sensor-in-Python).

[Project overview](https://wuumd2018.github.io/Plenoptic-Sensor-CNN/) · [Run the GUI](#run-the-gui) · [Measured results](#measured-accuracy-latency-and-computational-cost) · [Dataset](docs/DATASET.md) · [Reproduce training](#reproduce-the-experiment) · [Conventional simulator](https://github.com/WuUMD2018/Plenoptic-Sensor-in-Python)

The CNN receives camera intensity and eight physical calibration values. Separate hardware layers condition the convolutional features. Generating charge, requested phase magnitude, coefficients, and true wavefront are **not inputs to inference**. An explicit coherent-optimization reference remains available; CNN mode never silently falls back to it.

The trained checkpoint and all Python code for simulation, GPU data generation, architecture search, training, evaluation, benchmarks, GUI, and tests are included. Large generated datasets are reproducible from seeds and manifests rather than stored in Git.

## Ink edition · v1.1

The control interface now uses paper-gray panels, black typography, charcoal buttons and a hand-drawn monochrome optical header. Sliders, fields, tables, dialogs, selection states and warnings use black-to-gray tones. Scientific plots retain their original colors, backgrounds, labels and scales.

This is a presentation update. The trained CNN, checkpoint and reconstruction methods are unchanged. See the [ink style and verification notes](docs/INK_STYLE.md).

![Ink controls with the original scientific plots](docs/ink_validation/gui_ink.png)

![Six-charge validation in the Ink edition](docs/ink_validation/gui_vortex.png)

## Run the GUI

```sh
git clone https://github.com/WuUMD2018/Plenoptic-Sensor-CNN.git
cd Plenoptic-Sensor-CNN
```

On Windows, double-click **run_windows.bat**. On macOS/Linux, run `sh run_mac_linux.sh`. The launcher creates `.venv` and installs requirements on first use. Python 3.10+ is required; this build was tested on Windows/Python 3.13.2. Linux/macOS have not been executed in this verification.

Manual Windows setup:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m plenoptic_studio
```

On macOS/Linux use `.venv/bin/python`. The GUI loads `plenoptic_studio/cnn/checkpoints/default.pt` and uses CPU inference by default. A missing/incompatible checkpoint disables CNN runs with a visible explanation. **Load CNN checkpoint** accepts a replacement; **Coherent optimization (reference)** explicitly selects the nonlinear solver.

Set the hardware and compose a phase, then **Run plenoptic sensor**. Enable validation and select **Vortex charges (1–6)** or **Zernike modes (21)** for a sweep. The vortex sweep uses pure vortices with zero Zernike distortion; the Zernike sweep adds the selected vortex to each mode. Results show input/recovered charge, phase error, confidence, model latency, warnings, and camera consistency. Exports preserve the model fingerprint, backend, calibration and each completed case's settings.

## Architecture and hardware conditioning

```mermaid
flowchart LR
    I[Camera intensity] --> P[128 x 128 sqrt/log intensity channels]
    H[Eight physical calibration values] --> M[Hardware MLP]
    P --> C[Four convolutional stages]
    M --> F[Feature scales and offsets]
    F --> C
    C --> R[Dense hidden layers]
    M --> R
    R --> Z[20 Zernike coefficients]
    R --> Q[Seven charge logits]
    Z --> W[Wavefront synthesis]
    Q --> W
    classDef ink fill:whitesmoke,stroke:dimgray,color:black;
    class I,P,H,M,C,F,R,Z,Q,W ink;
    linkStyle default stroke:gray;
```

The residual network uses stages with **24, 48, 96 and 128 channels**, residual blocks, group normalization, SiLU activations, spatial pooling and dense hidden layers. A hardware MLP produces feature-wise scale/offset parameters (FiLM) and feeds the output head. Inputs are objective diameter/focal length, MLA pitch/focal length, beam diameter, pixel size, wavelength and spectral FWHM. Physical units are normalized internally; charge and requested phase P–V are excluded.

The output phase is `sum(c_j Z_j, j=2..21) + q atan2(y,x)`, with piston removed. This is a learned image-to-wavefront inverse **within a specified modal and single-vortex basis**, not unrestricted phase-map recovery. Gaussian amplitude and calibration are assumed known. The ideal vortex is achromatic; smooth Zernike optical-path phase scales with wavelength. Negative, displaced or multiple vortices and unknown amplitude require new labels, output heads and training.

Hardware conditioning lets one network use multiple calibrated designs. It does not guarantee arbitrary new hardware. Checkpoints record the sampled hardware designs and ranges; the GUI warns for unseen combinations and values outside those ranges. Whole held-out designs, a network without hardware inputs, photon noise and independent pupil sampling are tested below. New hardware may require measured calibration, new data and retraining. Softmax confidence can remain high on unsupported designs; use measured validation and camera-fit diagnostics, not confidence alone.

## Architecture search and training

Three candidates were trained for 30 epochs on **2,100 pilot training cases**. Architecture selection minimized mean circular phase RMSE on **700 independent validation cases**. This is a bounded search, not a claim of a globally optimal architecture. Pilot test/OOD splits were not used.

| Candidate | Parameters | Conv/linear FLOPs/image | Best validation circular RMSE | Epoch |
|---|---:|---:|---:|---:|
| Tiny | 295,479 | 16,432,192 | 0.3368 rad | 30 |
| Compact | 689,211 | 96,505,600 | 0.3113 rad | 28 |
| Residual (selected) | 1,354,699 | 208,303,232 | 0.2656 rad | 29 |

After fixing the architecture, an independent dataset with seed **20261118** was generated: **100,000 training**, **10,000 validation**, **10,000 test**, **2,000 held-out nominal-range hardware** and **2,000 extrapolated-hardware** cases. Seen-design splits use 32 designs; each hardware-holdout group uses eight different designs. The default geometry supplies 25% of seen-design samples. Charges 0–6 are balanced; signed single, sparse and dense Zernike mixtures span 0–8 rad smooth P–V.

Exact zero-distortion examples occur in training but are excluded from same-hardware validation/test to avoid duplicate pure-vortex images. Continuous labels, seeds and sample IDs are independent across splits. Hardware-holdout splits sample pure-vortex/flat cases with a 10% probability; the recorded counts are 222/2,000 (11.1%) for nominal-range hardware and 209/2,000 (10.45%) for extrapolated hardware. The seen-design test excludes these cases, so differences between these groups are not solely hardware effects. The hardware-conditioning ablation compares both networks on exactly the same held-out cases. The generator uses coherent forward physics accelerated by batched PyTorch matrix products/FFTs. CUDA float32 relative camera-image error versus the CPU float64 reference was **1.40e-7** in the recorded parity check. Generating and hashing all 124,000 cases took **28.31 s** on this machine. See [dataset definitions](docs/DATASET.md) and [experiment results](docs/cnn_validation/RESULTS.md).

## Measured accuracy, latency and computational cost

<!-- MEASURED_RESULTS_START -->
| Evaluation set | Images | Mean circular RMSE (rad) | 95th percentile (rad) | Exact charge accuracy |
| --- | --- | --- | --- | --- |
| Seen hardware / new phase | 10,000 | 0.0529 | 0.1602 | 100.00% |
| Unseen hardware / nominal range | 2,000 | 0.2856 | 1.7683 | 90.45% |
| Unseen hardware / extrapolation | 2,000 | 0.5041 | 1.7495 | 85.55% |

Hardware generalization is limited: these are synthetic results, not a guarantee for arbitrary sensor settings or experimental data. Here, **nominal range means the hardware-sampling bounds**, not necessarily within the extrema observed among the 32 sampled training designs. A test value inside those nominal bounds can therefore trigger the GUI's training-range warning. The held-out hardware (out-of-distribution, or OOD) splits also contain pure-vortex/flat examples sampled with a 10% probability, while seen-hardware validation/test omit exact pure cases to avoid deterministic-image leakage. Thus seen-to-OOD changes include a mixture-distribution change and do not isolate hardware alone.

Unseen hardware / nominal range design 105: **23.6%** charge accuracy and **1.5249 rad** mean RMSE (250 cases). Unseen hardware / extrapolation design 205: **14.4%** charge accuracy and **1.6287 rad** mean RMSE (250 cases).

Selected residual CNN: 1,354,699 parameters; 208.303 million Conv/Linear FLOPs per image (2 FLOPs/MAC; preprocessing, normalization, activation and phase synthesis excluded). Measured latency, conventional-method comparisons, ablation, uncertainty and provenance are documented in [the reproducible results report](docs/cnn_validation/RESULTS.md).

![Hardware generalization](docs/cnn_validation/hardware_generalization.png)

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

Results are mixed. Conditioning lowers mean phase RMSE for new phases on seen hardware and for extrapolated hardware. It raises mean phase RMSE for unseen hardware within the nominal sampling bounds. This single run does not establish a universal gain from hardware conditioning. Only one training seed was tested per condition.
<!-- MEASURED_RESULTS_END -->

**Metrics:** charge accuracy is exact integer agreement. Circular error is `angle(exp(i*(prediction-truth-offset)))`, with one circular-mean global phase-offset alignment and zero offset when the mean phasor vanishes. No gain, tilt, sign or rotation is fitted away. Reported mean RMSE averages per-image pupil RMSEs in radians. The GUI's `100 * max(0, 1 - RMSE / pi)` score is not correlation, confidence or classification accuracy. The GUI uses the upstream unwrapped, piston-aligned metric only when both the generated and reconstructed charges are zero; it uses circular scoring when either charge is nonzero.

**FLOPs:** one multiplication plus addition counts as two real FLOPs. CNN counts are exact for executed convolution/linear MACs at batch 1, 2×128×128 input. Normalization, activations, FiLM elementwise operations, pooling, preprocessing and phase synthesis are excluded. Conventional counts estimate actual executed dominant operations and disclose omissions. Partial counts are not exact total-FLOP ratios. Counting code is in [model.py](plenoptic_studio/cnn/model.py) and [benchmark.py](plenoptic_studio/cnn/benchmark.py); the papers do not report FLOPs.

**Latency:** the matched benchmark measures warmed single-image reconstruction, excluding generation, loading, metrics, plots and I/O. CNN timing includes preprocessing, transfers, network and phase synthesis, with GPU synchronization. Geometric timing includes both global and branch-cut solves. Coherent fitting uses precomputed charge templates; calibration cost is reported separately. CPU/GPU rows are separate. The GUI also reports the narrower network-forward-only timing.

## Comparison with Wu's papers

Published experiments use different hardware and metrics; they are contextual references, not same-dataset speedup or accuracy denominators.

| Publication | Reported accuracy measure | Reported latency | Reconstruction FLOPs |
|---|---|---|---|
| Wu, Ko & Davis, JOSA A (2015) | Seven single-mode DM-channel comparisons: correlation 0.842–0.993; RMS 0.20–0.62 wavelengths. Mixed example: correlation 0.917, RMS 0.54 wavelengths. | 3.1 ms CPU algorithm; about 13 ms complete acquisition/control loop. CPU model not identified in inspected text. | Not reported |
| Wu, Ko & Davis, Optics Letters (2016) | One charge-4 plate: jumps 2.10π, 2.01π, 2.18π, 2.05π, each expected 2π, over radii 4–15 mm; center excluded. | Not reported | Not reported |

The 2015 accuracy is from Table 4/mixed-mode discussion; timing is on page 7 of the [author preprint](https://arxiv.org/pdf/1504.02503), [DOI](https://doi.org/10.1364/JOSAA.32.000964). These are not dense-pupil circular RMSEs. The vortex measurements are from the 2016 phase-jump discussion/Fig. 6, [DOI](https://doi.org/10.1364/OL.41.003169); that paper does not report a 0–6 classifier or whole-pupil RMSE.

The local **paper-inspired geometric** baseline maps intensity to gradients, smooths them, detects circulation and integrates with a branch cut. It does not reproduce plate scattering, 3 m free-space propagation, all calibration, or the full experimental 20×20 MLA acquisition. Its poor synthetic results may reflect this mismatch. **Coherent nonlinear fitting** is a separate camera-fit optimizer, not Wu's published algorithm. No experimental superiority of the CNN is claimed.

The CNN moves cost into data generation/training and provides a fixed-cost online inverse with learned hardware-dependent features. It requires representative labels and can fail outside training. Geometric reconstruction avoids a training set but depends on gradient mapping and integration support. Coherent fitting needs a calibrated forward model and can require many iterations or converge to local minima.

## Reproduce the experiment

For GPU training choose a compatible build from the [official PyTorch installer](https://pytorch.org/get-started/locally/). This run used **PyTorch 2.14.1+cu130**, RTX 5090 (32 GB), driver 610.88. Use the environment's Python in these commands. Seeds and artifact hashes are recorded; CUDA kernels are not forced deterministic, so retraining may differ numerically.

```sh
# Independent pilot and architecture search.
python -m plenoptic_studio.cnn.data --output datasets/pilot --profile pilot --seed 20261117 --device cuda --batch-size 128
python -m plenoptic_studio.cnn.train search --dataset datasets/pilot --output runs/search --epochs 30 --batch-size 128 --seed 20261117 --device cuda --preload --patience 0

# Larger dataset, fixed winning architecture.
python -m plenoptic_studio.cnn.data --output datasets/full --profile full --seed 20261118 --device cuda --batch-size 128
python -m plenoptic_studio.cnn.train fit --dataset datasets/full --output runs/final --search runs/search/search.json --epochs 80 --batch-size 128 --seed 20261118 --device cuda --preload

# Same architecture/budget without hardware inputs.
python -m plenoptic_studio.cnn.train fit --dataset datasets/full --output runs/ablation --search runs/search/search.json --epochs 80 --batch-size 128 --seed 20261118 --device cuda --preload --no-conditioning

# Held-out evaluation after model selection.
python -m plenoptic_studio.cnn.train evaluate --dataset datasets/full --checkpoint runs/final/best.pt --output runs/evaluation --device cuda --preload
python -m plenoptic_studio.cnn.train evaluate --dataset datasets/full --checkpoint runs/ablation/best.pt --output runs/ablation_evaluation --device cuda --preload
python -m plenoptic_studio.cnn.benchmark --dataset datasets/full --checkpoint runs/final/best.pt --output runs/benchmark --device cpu --compare-devices --save-arrays
python -m plenoptic_studio.cnn.robustness --dataset datasets/full --checkpoint runs/final/best.pt --output runs/robustness --device cpu --per-charge 5
python -m unittest discover -s plenoptic_studio/tests -v
```

CPU generation/training works with `--device cpu`; omit `--preload` to stream memory-mapped arrays. Dataset `--train`, `--val`, `--test`, `--ood` flags override sizes. Generation refuses to overwrite nonempty destinations. For a new hardware family, change `TRAIN_BOUNDS` and the design sampler in [data.py](plenoptic_studio/cnn/data.py), regenerate disjoint splits, retrain and validate unseen hardware. Thirty-two training designs do not cover every combination in the eight-dimensional parameter ranges.

## Verification

The **v1.1 Ink interface passed 20 GUI regression tests** and a fresh **28-case Qt worker/export run**, covering a custom charge-4 mixture, all six vortex charges and all 21 Noll modes. Seven scientific canvases matched the previous edition **pixel for pixel** at fixed sizes; the CNN code, optical model and checkpoint retained identical SHA-256 hashes. See [current Ink screenshots and verification](docs/INK_STYLE.md).

The original numerical release passed **78 automated tests** covering propagation, phase metrics, image-only inference, hardware conditioning, dataset guards, conventional cost counting and GUI behavior. Its [model and GUI evidence](docs/cnn_validation/README.md), [test log](docs/cnn_validation/automated_tests.txt), and [recorded environment](docs/cnn_validation/tested_environment.txt) are retained as historical results. Default-geometry validation is a synthetic consistency check, not an experimental accuracy claim.

```sh
python -m plenoptic_studio.cnn.gui_verify --output cnn_gui_verification
python -m plenoptic_studio.cnn.report --runs runs --dataset datasets/full --output docs/cnn_validation
```

The checkpoint is 5,439,565 bytes. [Model metadata](plenoptic_studio/cnn/checkpoints/default.json) records its SHA-256, normalization, training bounds/designs, architecture and validation metrics. No dataset download or training is needed to run the shipped GUI.

## Scope and source

Training uses noiseless scalar paraxial, ideal-lens, finite-window physics with aligned square microlenses and known Gaussian amplitude/calibration. It omits read noise, saturation, unknown amplitude/scintillation, lenslet misregistration and calibration drift. Poisson and pupil-refinement checks are limited stress tests, not measured-data validation. Softmax confidence is not an accuracy guarantee; expected calibration error (ECE) of charge-classification confidence is reported separately.

```text
plenoptic_studio/
  optics.py                 coherent simulator and nonlinear reference
  gui.py                    shared native GUI and backend selection
  vortex_diagnostics.py     paper-inspired gradient/branch-cut diagnostic
  cnn/
    forward.py              batched propagation and preprocessing
    data.py                 scalable data generator and manifests
    model.py                CNN, hardware layers, checkpoints, FLOP counts
    train.py                search, training and held-out evaluation
    inference.py            camera-only inference and GUI adapters
    benchmark.py            conventional comparisons and timings
    robustness.py           noise and independent-pupil checks
    gui_verify.py           real Qt workers, snapshots and export checks
    report.py               reproducible result tables and scientific plots
    checkpoints/default.pt  shipped trained model
  tests/                    numerical, ML and GUI regressions
docs/cnn_validation/        measured reports, manifests, figures and evidence
```

Inherited conventional examples/docs are historical reference, not CNN performance. See [NOTICE](NOTICE), the original repository [CC0 license](LICENSE), and retained [upstream MIT license](LICENSE-UPSTREAM-MIT).
