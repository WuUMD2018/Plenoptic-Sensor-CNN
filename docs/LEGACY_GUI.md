# Conventional GUI reference

The CNN edition retains the optical controls, phase composer and validation/export workflows from Plenoptic Studio. Its default reconstruction backend is now the trained CNN.

The [original GUI documentation, images and videos](https://github.com/WuUMD2018/Plenoptic-Sensor-in-Python/blob/f4f5a82b543fe8312c54ebfe07d2a22cf735713e/README.md) describe the conventional edition at the exact imported revision. Those demonstrations and the inherited `plenoptic_studio/examples` results use conventional reconstruction; they are not CNN measurements.

See the [CNN quick start](../README.md) and [current GUI verification](cnn_validation/README.md) for this edition. The conventional simulator and solver remain in `plenoptic_studio/optics.py`, with separate paper-inspired diagnostics in `vortex_diagnostics.py`.
