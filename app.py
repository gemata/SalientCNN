import time

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

from sod_model import SODNet


@st.cache_resource
def load_model(checkpoint_path: str, device: torch.device):
    model = SODNet().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def preprocess(image_pil: Image.Image, image_size: int):
    image_rgb = image_pil.convert("RGB")
    image_np = np.array(image_rgb)
    resized = cv2.resize(image_np, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return image_np, tensor


def create_overlay(original_rgb: np.ndarray, pred_mask: np.ndarray):
    pred_mask = cv2.resize(pred_mask, (original_rgb.shape[1], original_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = np.zeros_like(original_rgb, dtype=np.uint8)
    heat[:, :, 0] = (pred_mask * 255).astype(np.uint8)
    overlay = cv2.addWeighted(original_rgb, 0.7, heat, 0.3, 0)
    return overlay


def main():
    st.title("Salient Object Detection Demo")

    checkpoint_path = st.text_input("Checkpoint path", "checkpoints/best.pt")
    image_size = st.number_input("Model input size", min_value=64, max_value=512, value=128, step=32)

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])
    if uploaded is None:
        st.info("Upload an image to run inference.")
        return

    image_pil = Image.open(uploaded)
    original_rgb, input_tensor = preprocess(image_pil, image_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, device)

    with torch.no_grad():
        start = time.perf_counter()
        pred = model(input_tensor.to(device))[0, 0].cpu().numpy()
        elapsed_ms = (time.perf_counter() - start) * 1000

    overlay = create_overlay(original_rgb, pred)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(original_rgb, caption="Input image")
    with col2:
        st.image(pred, caption="Predicted saliency mask", clamp=True)
    with col3:
        st.image(overlay, caption="Overlay")

    st.write(f"Inference time: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    main()
