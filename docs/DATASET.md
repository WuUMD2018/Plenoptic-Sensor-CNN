# Synthetic CNN dataset

The CNN receives a simulated camera image and eight physical calibration values. It predicts twenty physical Zernike coefficients (Noll j2–21, radians at the central wavelength) and an integer vortex charge from 0 through 6. Generating charge, smooth phase amplitude and coefficient labels are never network inputs.

## Generated runs

| Run | Seed | Train | Validation | Test | Hardware interpolation holdout | Hardware extrapolation holdout |
|---|---:|---:|---:|---:|---:|---:|
| Architecture pilot | 20261117 | 2,100 | 700 | 700 | 140 | 140 |
| Final training dataset | 20261118 | 100,000 | 10,000 | 10,000 | 2,000 | 2,000 |

The pilot contains 3,780 samples; the final dataset contains 124,000. Architecture selection uses pilot training/validation only. Final checkpoint selection uses final training/validation only. Test and hardware holdouts are reserved for evaluation.

Each manifest records the independently seeded splits, sample IDs, hardware IDs and full-precision designs, charge/mixture counts, source hashes and every array's SHA-256. The generated dataset fingerprints are:

- Pilot: `80bd5edf370a77947863870aa3f2ba42d09ae57a87c3bf62de5be3d50dd3a5c8`
- Final: `8cd35733afed4c31e3e9c6dc005ada1da165f4505976ee276319b72cd570d326`

These fingerprints identify the recorded artifacts. Regeneration with different source bytes, library versions or floating-point execution may produce a different fingerprint despite the same random seed.

## Hardware domain

There are 32 seen hardware designs: the exact application default and 31 seeded designs. The default supplies approximately 25% of each seen-hardware split. Eight additional designs are held out inside the training ranges, and eight are held out with at least one parameter outside those ranges. No held-out hardware design is used for training.

The eight network calibration values have this fixed order:

| Field | Units | Sampling range for seen designs |
|---|---|---:|
| Objective diameter | mm | 8–12 |
| Objective focal length | mm | 320–480 |
| Square MLA pitch | µm | 125–175 |
| MLA focal length | mm | 4–6 |
| Beam diameter | mm | 6–9 |
| Camera pixel size | µm | 4–6 |
| Central wavelength | nm | 532–780 |
| Spectral FWHM | nm | 0–1 |

Rejection sampling requires the objective f-number to exceed the MLA f-number and the beam diameter not to exceed the objective diameter. Thus the generated training pupils are not clipped. The exact default is `(10, 400, 150, 5, 8, 5, 633, 0.1)` in the table's order.

Extrapolation designs extend one or more ranges: objective diameter 12.5–14 mm, objective focal length 520–650 mm, MLA pitch 185–210 µm, MLA focal length 6.3–7 mm, beam diameter 9.2–10.5 mm, pixel size 6.3–7.5 µm, wavelength 450–510 nm, or bandwidth 2–8 nm. Long-MLA-focus cases also use the longer objective-focus range to preserve the f-number constraint. Consult the manifest for the actual finite designs; these ranges do not imply uniform coverage of every combination or support for arbitrary GUI settings.

## Labels and independent splits

Charges are balanced globally in each split and shuffled independently. Smooth phase shapes include signed single modes, sparse mixtures of two to six modes, and dense mixtures of all twenty observable modes. Nonzero smooth peak-to-peak phase is drawn continuously from 0.05–8 rad and normalized on the transmitted pupil before saving the physical coefficients.

Training and hardware-holdout draws use 10% pure vortex/flat cases, 15% single-mode cases, 50% sparse mixtures and 25% dense mixtures. Seen-hardware validation/test draws use 20% single-mode, 55% sparse and 25% dense mixtures. Exact zero-smooth-phase cases are excluded from seen-hardware validation/test because they would repeat deterministic pure-vortex images already available in training. Independent label seeds and distinct sample-ID ranges are used for every split. Repeated exact pure cases may occur within training.

## Images and storage

The batched Torch forward model uses the calibrated matrices and grids from `OpticalModel`: an 80×80 entrance pupil, the normal camera grid with a 192-pixel minimum and 384-pixel cap, coherent Fourier/Fresnel propagation, and incoherent spectral intensity summation. The ideal vortex factor `exp(i q θ)` is achromatic; only the smooth Zernike optical-path distortion scales with wavelength. The baseline dataset contains no detector noise.

Raw intensity is area-resized to 128×128 and divided by its resized mean. The two input channels are `sqrt(I / mean(I))` and `log1p(I / mean(I))`. These channels are stored as float16; hardware and coefficients are float32. The raw native-size image can be regenerated from saved physical coefficients, charge and the manifest's full-precision hardware design.

Each split directory contains:

| File | Shape | Meaning |
|---|---|---|
| `images.npy` | N×2×128×128 | Preprocessed camera channels |
| `hardware.npy` | N×8 | Raw physical calibration values |
| `coefficients.npy` | N×20 | Physical smooth-phase coefficients in radians |
| `charges.npy` | N | Charge labels, int64 |
| `hardware_id.npy` | N | Manifest design IDs |
| `sample_id.npy` | N | Distinct deterministic sample IDs |
| `smooth_ptp.npy` | N | Generated smooth-phase amplitude label |
| `mixture_kind.npy` | N | Pure/single/sparse/dense label |

The final dataset occupies approximately 8.1 GB for images plus metadata arrays. NumPy memory mapping permits training without loading every file into system RAM. Neither `smooth_ptp.npy` nor `mixture_kind.npy` is a CNN input.

## Reproduce generation

```sh
python -m plenoptic_studio.cnn.data --output datasets/pilot --profile pilot --seed 20261117 --device cuda --batch-size 128
python -m plenoptic_studio.cnn.data --output datasets/full --profile full --seed 20261118 --device cuda --batch-size 128
```

Use `--device cpu` where CUDA is unavailable. Generation refuses to overwrite a nonempty directory. The recorded RTX 5090 runs took approximately 5.65 seconds for the pilot and 28.31 seconds for the final dataset, excluding interpreter startup; these timings include writing and hashing on that system and are not hardware-independent performance guarantees.

CPU and CUDA parity checks covered double and float32 propagation. A default-geometry four-case check measured relative L2 intensity discrepancies of approximately `4.11e-16` for CUDA double and `1.40e-7` for CUDA float32 against the NumPy double reference. Tests also cover nonzero charges, multiple wavelengths and an odd pupil grid containing the singular center.

## Scope of robustness checks

The separate `plenoptic_studio.cnn.robustness` command evaluates a frozen checkpoint on a fixed held-out subset, comparing 80/120 pupil samples and Poisson observations with expected total counts of 10⁶/10⁵. It preserves physical coefficients across grids and scores every condition on one 80×80 metric grid. This additional check does not establish full propagation convergence, experimental accuracy, or robustness to detector effects and calibration errors absent from the model.
