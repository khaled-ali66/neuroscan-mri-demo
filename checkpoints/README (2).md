Model files for the NeuroScan demo.

- `neuroscan_cls.keras.part1` to `.part4`: the 35 MB EfficientNetV2B0 classifier, split into four files because some uploaders cap a single file at 25 MiB. `ckpt.py` joins them at startup; the join is byte-identical to the original checkpoint and gives identical predictions.
- `neuroscan_seg.keras`: the attention U-Net segmentation model (4 MB), used as-is.
