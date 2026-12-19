---
title: NeuroScan MRI
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
python_version: "3.12"
---

# NeuroScan MRI

Upload a brain MRI slice and get the predicted tumour class with a confidence
score, a Grad-CAM overlay showing what drove the prediction, and the
segmentation mask as a separate, experimental output.

Research demo only. Not a medical device, not validated for clinical use, and
not a substitute for a radiologist.

## What is in here

| File | What it is |
| --- | --- |
| `app.py` | Streamlit app. Model loading, preprocessing, Grad-CAM and the MRI-likeness gate are lifted unchanged from the source repo. |
| `checkpoints/neuroscan_cls.keras` | EfficientNetV2B0 classifier, four classes: glioma, meningioma, pituitary, notumor. |
| `checkpoints/neuroscan_seg.keras` | Attention U-Net segmentation model. |
| `requirements.txt` | Pinned dependencies. `tensorflow-cpu` instead of `tensorflow`, which is all a CPU Space needs. |

`sdk_version` is left out on purpose so the Space uses Hugging Face's supported
Streamlit build; the exact version comes from `requirements.txt`. `python_version`
is pinned to 3.12 because `keras==3.13.2` needs Python 3.11 or newer.

Both checkpoints are loaded from the local `checkpoints/` folder. Nothing is
downloaded from GitHub at runtime.

## How it works

- **Classification.** The image is converted to RGB, resized to 224x224 and fed
  as float32 in [0, 255] - the same pipeline the checkpoint was trained with.
  The repo's own inference script crops to the segmentation mask first; that
  crop cost about 20 points of accuracy in testing (76.7% vs 96.7% on the same
  60 images), so this app classifies the whole slice instead.
- **Grad-CAM.** Gradients of the predicted class taken at the last convolution
  of the EfficientNet backbone, ReLU'd and normalised, then overlaid.
- **Segmentation.** Grey input scaled to [0, 1], mask threshold 0.40 as in the
  repo. The model's own evaluation is weak: global Dice 0.28, sensitivity 0.18
  over 860 test pairs, and it returns an empty mask on most slices. Shown as a
  hint only; it does not affect the class prediction.
- **Input check.** A saturation / colour-uniformity / darkness / contrast test
  from the repo. It rejects colour photos and ordinary pictures, but it is not
  a real out-of-distribution detector: other greyscale medical images,
  screenshots and diagrams can pass.

## Source

Code and weights: https://github.com/afathy715555/Neuroscan_MRI

## Limitations

Trained and evaluated on a single public brain MRI dataset (BRISC 2025,
224x224 slices, four classes). Real clinical scans have different contrast,
orientation, slice thickness and metadata. The confidence number is the
softmax output, not a calibrated probability. Do not use for any clinical
decision.
