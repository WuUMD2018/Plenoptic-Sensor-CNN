# Trained CNN GUI verification

The bundled residual CNN completed 28 real Qt worker cases using CPU inference: the default Zernike mixture with charge 4, pure vortex charges 1–6, and individual Noll modes 1–21 at charge 0. These are synthetic, noiseless checks at the default hardware design, which was included in training. They do not establish accuracy on unseen hardware or experimental data. The GUI warns when a hardware combination was absent from training, even when its individual values fall inside the training bounds.

| Cases | Charge matches | Mean phase RMSE (rad) | Maximum phase RMSE (rad) |
|---|---:|---:|---:|
| Custom mixture, charge 4 | 1 / 1 | 0.044188 | 0.044188 |
| Pure vortex charges 1–6 | 6 / 6 | 0.004411 | 0.004855 |
| Individual Noll modes 1–21 | 21 / 21 | 0.017091 | 0.044023 |

Vortex errors use circular residuals after global phase alignment. The charge-zero Noll cases use unwrapped residuals after piston removal. Piston alone has no observable phase distortion; its phase-similarity percentage is therefore N/A. Charge matches and phase errors are measured separately.

All conventional reconstruction routes were patched to fail if called, so these results cannot come from a silent optimizer fallback. Verification checked finite arrays, CNN metadata and checkpoint hashes, row selection, retention of the custom result after both sweeps, and preservation of completed settings after controls were edited. Export checks found all 28 NPZ snapshots and the expected 6- and 21-page PDFs. No accuracy threshold was used to accept the functional test.

The images below are actual Qt offscreen renders, not screenshots of the user's desktop. Both 1480×1040 and 1120×780 windows were inspected. At the compact size, the six vortex rows and scope note remain visible; the plots scroll vertically.

![Custom charge-four CNN reconstruction](gui_cnn.png)

![All six vortex charges in the compact GUI](gui_vortex_compact.png)

The [case metrics CSV](gui_case_metrics.csv) and [verification JSON](gui_verification.json) contain every charge, phase error, probability, warning and measured network latency. The first custom inference took about 457 ms with cold CPU initialization; subsequent median network times were 10.8 ms for vortex cases and 14.9 ms for Noll cases. These are individual GUI timings under concurrent machine activity, not a controlled benchmark. Network latency excludes optical generation, preprocessing, phase synthesis, scoring and plotting; charge probabilities are uncalibrated softmax values.

Exports are retained in [custom](custom/run_settings.json), [vortex](vortex/vortex_run_settings.json), and [Zernike](zernike/run_settings.json) folders. Each includes the original parameter and checkpoint snapshots, numerical arrays, and figures. The sweep reports are [six vortex pages](vortex/vortex_charges_1_to_6.pdf) and [21 Noll pages](zernike/validation_21_modes.pdf). Additional renders show the [full vortex sweep](gui_vortex_sweep.png), [full Zernike sweep](gui_zernike_sweep.png), [compact custom view](gui_cnn_compact.png), and [compact Zernike view](gui_zernike_compact.png).

Reproduce from the repository root after installing the project:

```sh
python -m plenoptic_studio.cnn.gui_verify --output cnn_gui_verification --publication-image docs/cnn_validation/gui_cnn.png --threads 2
```

The complete Python harness is [gui_verify.py](../../plenoptic_studio/cnn/gui_verify.py). A different checkpoint can be supplied with `--checkpoint`. Run-specific accuracy and timings may differ with another trained model or environment.
