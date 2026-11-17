# Ink Edition interface policy

Plenoptic Studio CNN 1.1.0 uses a neutral black-and-gray interface: paper-gray surfaces, dark text, charcoal actions and restrained borders. The interface changes are separate from the scientific plots and the trained reconstruction model.

## Palette and component states

| Role | Color | Use |
| --- | --- | --- |
| Window background | `#ececec` | Main window and dialog surroundings |
| Panel surface | `#f8f8f8` | Control groups and content panels |
| Primary ink | `#171717` | Labels, values and headings |
| Secondary text | `#575757` | Supporting text and status descriptions |
| Border | `#aaaaaa` | Neutral separators and field outlines |
| Action surface | `#252525` | Primary buttons and selected states |
| Inverse text | `#ffffff` | Text on dark controls |

Interface color values use equal red, green and blue channels. A serif heading supplies the ink-page character; ordinary labels and numerical inputs retain the established readable interface typography.

Selection, hover, pressed, focus and disabled states use different tones and borders. Keyboard focus must remain visible. Warnings retain their explicit symbols and wording, with a dark rule and bold text; success and warning meanings must not depend on a green/orange distinction. Disabled actions remain visibly different from available actions.

The policy covers the main controls, sliders, spin boxes, buttons, tabs, tables, combo-box popups, tooltips, scrollbars and application-owned dialogs. The optical-bench illustration and README header are explanatory artwork, not scientific data plots, and follow the neutral palette.

File pickers use Qt dialogs so the application palette applies consistently. Standard dialog icons are converted to grayscale while retaining transparency. Context menus keep their existing copy/paste actions, with the same neutral selection treatment. Operating-system window frames remain controlled by the operating system.

## Scientific plot exception

Scientific figures retain their existing colors, backgrounds, scales and numerical content. This includes:

- Camera intensity and its `magma` scale.
- Phase and residual maps and their `RdBu_r` scales.
- The phase composer's `turbo` surface.
- Gaussian intensity and its `inferno` scale.
- Existing validation, learning-curve and comparison figures.

Dialog surrounds follow the neutral interface while embedded plotting canvases preserve the original scientific appearance. Figure exports retain their plot colors. CSV, JSON and NPZ exports retain their numerical meanings and schemas.

The README uses neutral artwork and normal Markdown. Its page background, links and code rendering still follow the reader's GitHub theme; repository Markdown does not override GitHub's application theme.

## Model and interpretation

The Ink edition changes presentation. It does not retrain the CNN or alter its inputs, coefficients, charge classes, checkpoint, optical model, phase metrics or warning thresholds. Existing accuracy/latency tables remain measurements of the recorded numerical experiment, not new performance claims associated with this visual update.

The model's limitations remain relevant: high confidence does not guarantee a correct charge, and individually in-range optical values can form an unseen hardware combination. See the [measured results and limitations](cnn_validation/RESULTS.md). The grayscale warning treatment preserves the same diagnostic wording.

## Verification

Verification of the final styled source passed. The [release check summary](ink_validation/qa_summary.json) records the scope and captured views.

- **Scientific appearance and model preservation:** all seven fixed-size scientific figure canvases were pixel-identical to the pre-style baseline. All six checked scientific arrays, all 13 protected CNN/optics files (including the checkpoint), and the simulation worker's syntax tree were unchanged. See the [comparison hashes and pixel counts](ink_validation/plot_and_backend_preservation.json).
- **GUI behavior and exports:** all [20 GUI tests](ink_validation/gui_tests.log) and [28 fresh worker/export cases](ink_validation/gui_verification.json) passed. These are release regression checks, separate from the original model-training and benchmark experiments.
- **Known failure behavior:** two earlier pixel-size control/failure cases retained their recovered charges, phase errors and warning text; image-fit differences were below `2e-16`. The charge mismatch remains visible in the failing case. See the [unchanged failure/control replay](ink_validation/pixel_warning_regression.json).
- **Neutral controls:** seven additional Qt captures contained zero non-gray pixels outside the explicitly excluded scientific canvases. Full and compact windows, composer and Gaussian dialogs, validation/backend popups, and missing-checkpoint behavior were inspected. See the [capture measurements](ink_validation/control_capture_report.json).

The screenshots are rendered from actual Qt widgets using the offscreen renderer; they do not show operating-system window decorations. The [compact vortex-validation view](ink_validation/gui_vortex_compact.png) shows the neutral controls beside the preserved colored plots. The [checkpoint warning dialog](ink_validation/missing_checkpoint_dialog_ink.png) shows the grayscale warning treatment.
