from pathlib import Path
import json
import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="Bone Tumor Image Classifier", page_icon="🦴", layout="centered")
st.title("🦴 Bone Tumor X-ray Classifier")
st.warning(
    "**Educational prototype only — not for diagnosis.** This tool cannot diagnose or rule out cancer. "
    "Do not use its output for treatment decisions. Consult a qualified radiologist/clinician for medical concerns."
)
st.write("Upload a bone X-ray image to demonstrate binary image classification. The model output is an uncalibrated score, not a clinical probability.")
MODEL_PATH = Path("artifacts/best_model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model(path_string):
    checkpoint = torch.load(path_string, map_location=DEVICE)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(DEVICE)
    size = int(checkpoint.get("image_size", 224))
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    return model, tf

uploaded = st.file_uploader("Choose an X-ray image", type=["jpg","jpeg","png","bmp","webp"])
if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if not MODEL_PATH.exists():
            st.error("No trained model found. First follow README.md to prepare data and run src/train.py.")
        elif st.button("Run educational demo", type="primary"):
            model, tf = load_model(str(MODEL_PATH))
            tensor = tf(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
            # ImageFolder sorts alphabetically: normal=0, tumor=1
            label = "Tumor-labelled" if probs[1] >= probs[0] else "Normal-labelled"
            st.subheader(f"Model output: {label}")
            st.write(f"Normal class score: **{probs[0]:.3f}**")
            st.write(f"Tumor class score: **{probs[1]:.3f}**")
            st.caption("Scores are model outputs and are not calibrated probabilities or a diagnosis.")
            st.info("A normal-looking model output does not exclude disease. Seek professional assessment for symptoms or clinical concerns.")
    except Exception as exc:
        st.error(f"Could not process image: {exc}")
st.divider()
st.caption("Research/teaching use only. Do not upload identifiable patient data to an unapproved service.")
