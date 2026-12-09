"""Streamlit demo for FabricGuard image classification and Grad-CAM heatmaps."""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from model import FabricCNN


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "models" / "fabricguard_cnn.pth"

st.set_page_config(page_title="FabricGuard", page_icon="🧵", layout="wide")
st.title("FabricGuard — Fabric Defect Inspector")
st.write("Upload a fabric image to predict its defect category and view an approximate attention heatmap.")


@st.cache_resource
def load_model():
    if not CHECKPOINT_PATH.is_file():
        return None, None, None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = FabricCNN(len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize(180),
            transforms.CenterCrop(checkpoint.get("image_size", 224)),
            transforms.ToTensor(),
            transforms.Normalize(tuple(checkpoint["mean"]), tuple(checkpoint["std"])),
        ]
    )
    return model, checkpoint["class_names"], preprocess, device


def make_heatmap(model, tensor, image_rgb, target_layer, device):
    cache = {"activation": None, "gradient": None}

    def capture_activation(_module, _inputs, output):
        cache["activation"] = output
        output.register_hook(lambda gradient: cache.__setitem__("gradient", gradient))

    handle = target_layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    logits = model(tensor.to(device))
    class_index = int(logits.argmax(dim=1).item())
    logits[0, class_index].backward()
    handle.remove()

    activation = cache["activation"].detach()
    gradient = cache["gradient"].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image_rgb.shape[:2], mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam -= cam.min()
    cam /= max(float(cam.max()), 1e-8)

    heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image_rgb, 0.58, heat, 0.42, 0)
    probabilities = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    return class_index, probabilities, overlay


model, class_names, preprocess, device = load_model()
if model is None:
    st.info("The trained model is not here yet. Run `python train.py` first, then reopen this page.")
else:
    uploaded = st.file_uploader("Choose a fabric image", type=["jpg", "jpeg", "png"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        image_rgb = np.asarray(image)
        tensor = preprocess(image).unsqueeze(0)
        target_layer = model.gradcam_layer
        class_index, probabilities, overlay = make_heatmap(model, tensor, image_rgb, target_layer, device)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded fabric image", use_container_width=True)
        with col2:
            st.image(overlay, caption="Approximate model attention heatmap", use_container_width=True)

        st.subheader(f"Prediction: {class_names[class_index]}")
        st.metric("Model confidence", f"{probabilities[class_index] * 100:.1f}%")
        if probabilities[class_index] < 0.70:
            st.warning("Low confidence: please review this image manually.")
        st.caption(
            "The heatmap shows image areas that influenced the classification. "
            "It is an approximate visual aid, not a verified defect boundary."
        )
        st.write("Class probabilities")
        for name, probability in sorted(zip(class_names, probabilities), key=lambda item: item[1], reverse=True):
            st.write(f"{name}: {probability * 100:.1f}%")
