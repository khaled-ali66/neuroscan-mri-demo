"""NeuroScan MRI - browser demo.

Upload a brain MRI slice, get the predicted tumour class with a confidence
score and a Grad-CAM overlay, plus the segmentation mask as a separate,
clearly-labelled experimental output.

Model code and preprocessing are lifted from
https://github.com/afathy715555/Neuroscan_MRI
(neuroscan/inference.py and neuroscan/explainability.py). The maths is
unchanged; this file only drops the parts the demo does not need.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from ckpt import checkpoint_path

# --------------------------------------------------------------------------
# Constants - same values as the repo's config.yaml and inference.py
# --------------------------------------------------------------------------
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]  # checkpoint order
DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumour",
    "notumor": "No tumour",
}
IMG_SIZE = 224                       # both models take 224x224
SEG_THRESHOLD = 0.40                 # inference.py: binary_mask = pred > 0.40
CONFIDENCE_THRESHOLD = 0.70          # inference.py: CONFIDENCE_THRESHOLD
CLS_CKPT = "checkpoints/neuroscan_cls.keras"
SEG_CKPT = "checkpoints/neuroscan_seg.keras"


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    cls_model = tf.keras.models.load_model(checkpoint_path(CLS_CKPT), compile=False)
    seg_model = tf.keras.models.load_model(checkpoint_path(SEG_CKPT), compile=False)
    return cls_model, seg_model


# --------------------------------------------------------------------------
# MRI-likeness gate - copied from neuroscan/inference.py:validate_mri_image
# --------------------------------------------------------------------------
def validate_mri_image(image_bgr):
    failed_checks = []
    scores = []

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mean_saturation = float(np.mean(hsv[:, :, 1]))
    sat_ok = mean_saturation < 30
    scores.append(1.0 if sat_ok else max(0.0, 1.0 - (mean_saturation - 30) / 120))
    if not sat_ok:
        failed_checks.append(
            f"High colour saturation ({mean_saturation:.0f}/255): MRI slices are greyscale"
        )

    b, g, r = cv2.split(image_bgr.astype(np.float32))
    channel_diff = (float(np.mean(np.abs(r - g))) + float(np.mean(np.abs(g - b)))) / 2
    gray_ok = channel_diff < 15
    scores.append(1.0 if gray_ok else max(0.0, 1.0 - (channel_diff - 15) / 60))
    if not gray_ok:
        failed_checks.append(
            f"Non-uniform colour channels (avg diff={channel_diff:.1f}): MRI slices are greyscale"
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dark_pixel_ratio = float(np.sum(gray < 30) / gray.size)
    dark_ok = dark_pixel_ratio > 0.20
    scores.append(1.0 if dark_ok else dark_pixel_ratio / 0.20)
    if not dark_ok:
        failed_checks.append(
            f"Insufficient dark background ({dark_pixel_ratio * 100:.1f}%): MRI slices have dark surrounds"
        )

    mean_brightness = float(np.mean(gray))
    std_brightness = float(np.std(gray))
    brightness_ok = mean_brightness < 160 and std_brightness > 15
    scores.append(1.0 if brightness_ok else 0.3)
    if not brightness_ok:
        if mean_brightness >= 160:
            failed_checks.append(
                f"Image too bright (mean={mean_brightness:.0f}): MRI slices are predominantly dark"
            )
        if std_brightness <= 15:
            failed_checks.append(
                f"Low contrast (std={std_brightness:.1f}): MRI slices have high contrast tissue boundaries"
            )

    ood_score = float(np.mean(scores))
    is_valid = len(failed_checks) <= 1 and ood_score >= 0.55
    return {"is_valid_mri": is_valid, "ood_score": ood_score, "failed_checks": failed_checks}


# --------------------------------------------------------------------------
# Grad-CAM - copied from neuroscan/explainability.py
# --------------------------------------------------------------------------
def _find_last_conv_layer(model):
    last_conv_name = None
    for layer in model.layers:
        if isinstance(
            layer,
            (
                tf.keras.layers.Conv2D,
                tf.keras.layers.DepthwiseConv2D,
                tf.keras.layers.SeparableConv2D,
            ),
        ):
            last_conv_name = layer.name
    return last_conv_name


def generate_gradcam_heatmap(model, img_array, target_class_idx=None, last_conv_layer_name=None):
    img_tensor = tf.cast(img_array, tf.float32)

    backbone = None
    head_layers = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            backbone = layer
        elif not isinstance(layer, tf.keras.layers.InputLayer):
            head_layers.append(layer)

    if backbone is not None:
        conv_name = last_conv_layer_name or _find_last_conv_layer(backbone)
        if conv_name is None:
            raise ValueError("No Conv2D layer found inside the backbone sub-model.")
        target_layer = backbone.get_layer(conv_name)
        feature_extractor = tf.keras.Model(
            inputs=backbone.input,
            outputs=target_layer.output,
            name="gradcam_feature_extractor",
        )
        with tf.GradientTape() as tape:
            conv_out = feature_extractor(img_tensor, training=False)
            tape.watch(conv_out)
            x = conv_out
            for layer in head_layers:
                if isinstance(layer, tf.keras.layers.Dense) and layer == head_layers[-1]:
                    # Raw logits: softmax saturates and flattens the heatmap.
                    w, b = layer.get_weights()
                    x = tf.matmul(x, w) + b
                else:
                    x = layer(x, training=False)
            preds = x
            if target_class_idx is None:
                target_class_idx = int(tf.argmax(preds[0]))
            class_score = preds[:, target_class_idx]
        grads = tape.gradient(class_score, conv_out)
    else:
        conv_name = last_conv_layer_name or _find_last_conv_layer(model)
        if conv_name is None:
            raise ValueError("No Conv2D layer found in the model.")
        target_layer = model.get_layer(conv_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs, outputs=[target_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_tensor, training=False)
            tape.watch(conv_out)
            if target_class_idx is None:
                target_class_idx = int(tf.argmax(preds[0]))
            class_score = preds[:, target_class_idx]
        grads = tape.gradient(class_score, conv_out)

    if grads is None:
        raise ValueError("Gradient computation returned None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_out[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def superimpose_heatmap(img_rgb, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 1 - alpha, heatmap_colored, alpha, 0)


# --------------------------------------------------------------------------
# Preprocessing / inference
# --------------------------------------------------------------------------
def to_rgb_array(uploaded_file):
    """Read any common upload into an RGB uint8 array (drops alpha, expands greyscale)."""
    img = Image.open(uploaded_file)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(background, img)
    return np.array(img.convert("RGB"))


def classify(cls_model, rgb):
    """Exactly how the checkpoint was trained: RGB, resized to 224x224, float32 in [0, 255]."""
    batch = tf.image.resize(rgb.astype(np.float32), (IMG_SIZE, IMG_SIZE))[tf.newaxis, ...].numpy()
    probs = cls_model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(probs))
    return {
        "batch": batch,
        "index": idx,
        "label": CLASSES[idx],
        "confidence": float(probs[idx]),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }


def segment(seg_model, rgb):
    """Same as inference.py: grey, 224x224, scaled to [0, 1], threshold 0.40."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    prob = seg_model.predict(small[tf.newaxis, ..., tf.newaxis], verbose=0)[0, :, :, 0]
    mask = (prob > SEG_THRESHOLD).astype(np.uint8)
    base = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE)).copy()
    overlay = base.copy()
    overlay[mask == 1] = [255, 60, 60]
    blended = cv2.addWeighted(base, 0.55, overlay, 0.45, 0)
    mask_view = (mask * 255).astype(np.uint8)
    return mask, mask_view, blended


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="NeuroScan MRI", page_icon="🧠", layout="centered")

st.title("NeuroScan MRI")
st.caption(
    "Research demo of the NeuroScan pipeline: EfficientNetV2B0 classification of "
    "brain MRI slices, with Grad-CAM and an experimental segmentation mask. "
    "Not a medical device and not for diagnosis."
)

cls_model, seg_model = load_models()

uploaded = st.file_uploader("Upload a brain MRI slice", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Pick a JPG or PNG brain MRI slice to start.")
    with st.expander("What this demo does, and what it does not"):
        st.markdown(
            """
**Classifier.** EfficientNetV2B0 fine-tuned on four classes: glioma, meningioma,
pituitary tumour, no tumour. The image is converted to RGB, resized to 224x224,
and fed to the network as float32 in [0, 255] - exactly how it was trained. The
checkpoint reports 96.3% accuracy on 1,000 held-out images from its own test set.

**Grad-CAM.** Shows which regions of the slice pushed the prediction, computed at
the last convolutional layer of the backbone.

**Segmentation.** An attention U-Net that draws the tumour region. Its own
evaluation is weak (global Dice 0.28, sensitivity 0.18 over 860 test pairs), so it
is shown as a rough hint only and plays no part in the classification.

**Input check.** A simple greyscale/darkness/contrast test rejects obvious
non-MRI images such as colour photos. It is not a real out-of-distribution
detector: other greyscale medical images, screenshots and diagrams can pass it.
            """
        )
    st.stop()

rgb = to_rgb_array(uploaded)
image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

gate = validate_mri_image(image_bgr)
if not gate["is_valid_mri"]:
    st.error("This image does not look like a brain MRI slice, so no prediction is shown.")
    st.write(f"MRI-likeness score: **{gate['ood_score'] * 100:.0f}%** (needs 55% or more)")
    for check in gate["failed_checks"]:
        st.write(f"- {check}")
    st.caption("The models were trained only on brain MRI slices; running them on other images gives meaningless answers.")
    st.stop()

with st.spinner("Running the models..."):
    result = classify(cls_model, rgb)
    heatmap = generate_gradcam_heatmap(cls_model, result["batch"], target_class_idx=result["index"])
    mask, mask_view, seg_overlay = segment(seg_model, rgb)

view = tf.image.resize(rgb.astype(np.float32), (IMG_SIZE, IMG_SIZE)).numpy().astype(np.uint8)
has_cam = float(np.max(heatmap)) > 0
gradcam = superimpose_heatmap(view, heatmap) if has_cam else view

st.subheader(DISPLAY[result["label"]])
st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
if result["confidence"] < CONFIDENCE_THRESHOLD:
    st.warning(
        f"Below the {CONFIDENCE_THRESHOLD * 100:.0f}% confidence threshold: the slice is ambiguous "
        "for this model, so treat the label as a guess."
    )

st.markdown("**Class probabilities**")
for name in sorted(CLASSES, key=lambda c: result["probabilities"][c], reverse=True):
    st.progress(
        result["probabilities"][name],
        text=f"{DISPLAY[name]}: {result['probabilities'][name] * 100:.1f}%",
    )

left, right = st.columns(2)
with left:
    st.image(
        gradcam,
        caption="Grad-CAM: red areas pushed the prediction" if has_cam else "Grad-CAM gave no signal for this slice",
        use_container_width=True,
    )
with right:
    st.image(view, caption="Input as the model sees it (224x224)", use_container_width=True)

st.markdown("**Segmentation (experimental)**")
coverage = float(mask.mean()) * 100
if mask.sum() == 0:
    st.caption(
        "The segmentation model found no tumour region in this slice. "
        "It returns an empty mask on most slices, so an empty result says nothing either way."
    )
else:
    st.caption(
        f"The segmentation model marked {coverage:.1f}% of the slice. Weak model: global Dice 0.28 "
        "on its own test set, so treat this as a rough hint, not a tumour outline."
    )
left, right = st.columns(2)
with left:
    st.image(mask_view, caption="Raw mask (white = marked)", use_container_width=True)
with right:
    st.image(seg_overlay, caption="Mask over the slice", use_container_width=True)

with st.expander("How this prediction was made"):
    st.markdown(
        f"""
- **Input:** {rgb.shape[1]}x{rgb.shape[0]} px, converted to RGB and resized to {IMG_SIZE}x{IMG_SIZE}.
- **Classifier:** `checkpoints/neuroscan_cls.keras` (EfficientNetV2B0), softmax over {CLASSES}.
- **Grad-CAM:** gradients of the predicted class at the last convolution of the backbone.
- **Segmentation:** `checkpoints/neuroscan_seg.keras`, grey input scaled to [0, 1], mask threshold {SEG_THRESHOLD}.
- **Input check:** MRI-likeness score {gate['ood_score'] * 100:.0f}%.
        """
    )
