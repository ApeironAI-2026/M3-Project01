"""
Brain Tumor Classification — Streamlit App
Apeiron AI | Deep Learning Course

Run: streamlit run app.py
"""
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
import os
import numpy as np

# ── Page Config ────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Classifier",
    page_icon="🧠",
    layout="centered"
)

# ── Model Architecture (must match training) ───────
class BrainTumorCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# ── Load Model ─────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'brain_tumor_model.pth')
    class_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'class_names.json')

    # Try loading saved model
    device = torch.device('cpu')
    model = BrainTumorCNN(num_classes=4)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        st.sidebar.success("✅ Model loaded successfully!")
    else:
        st.sidebar.warning("⚠️ No trained model found. Train the model first using the notebook.")
        st.sidebar.info(f"Expected: {os.path.abspath(model_path)}")

    model.eval()

    # Load class names
    if os.path.exists(class_path):
        with open(class_path) as f:
            class_names = json.load(f)
    else:
        class_names = ['glioma_tumor', 'meningioma_tumor', 'no_tumor', 'pituitary_tumor']

    return model, class_names, device

# ── Preprocessing ──────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ── UI ─────────────────────────────────────────────
st.title("🧠 Brain Tumor Classification")
st.markdown("**Upload an MRI image to classify the type of brain tumor.**")
st.markdown("*Powered by PyTorch CNN | Apeiron AI*")
st.markdown("---")

model, class_names, device = load_model()

# Display class info
with st.expander("ℹ️ About the Classes"):
    st.markdown("""
    - **Glioma Tumor**: Arises from glial cells. Most common primary brain tumor.
    - **Meningioma Tumor**: Grows from the meninges (membranes around the brain).
    - **No Tumor**: Normal brain MRI scan with no visible tumor.
    - **Pituitary Tumor**: Grows on the pituitary gland at the base of the brain.
    """)

# File uploader
uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert('RGB')

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded MRI Image", use_container_width=True)

    # Predict
    with st.spinner("Analyzing MRI image..."):
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0]
            confidence, predicted_idx = probabilities.max(0)

        predicted_class = class_names[predicted_idx.item()]
        conf_pct = confidence.item() * 100

    # Display results
    with col2:
        st.markdown("### 📊 Prediction Results")

        # Color code by result
        if predicted_class == 'no_tumor':
            st.success(f"**{predicted_class.replace('_', ' ').title()}**")
        else:
            st.error(f"**{predicted_class.replace('_', ' ').title()}**")

        st.metric("Confidence", f"{conf_pct:.1f}%")

        # Probability bars
        st.markdown("#### Class Probabilities")
        for i, name in enumerate(class_names):
            prob = probabilities[i].item() * 100
            st.progress(prob / 100, text=f"{name.replace('_', ' ').title()}: {prob:.1f}%")

    # Detailed probabilities table
    st.markdown("---")
    st.markdown("### Detailed Results")
    import pandas as pd
    df = pd.DataFrame({
        'Class': [n.replace('_', ' ').title() for n in class_names],
        'Probability': [f"{probabilities[i].item()*100:.2f}%" for i in range(len(class_names))]
    })
    st.table(df)

else:
    st.info("👆 Upload an MRI brain scan image to get started.")
    st.markdown("""
    ### How to use:
    1. Click **Browse files** above
    2. Select a brain MRI image (JPG/PNG)
    3. Wait for the model to analyze
    4. View the classification result and confidence
    """)

# Footer
st.markdown("---")
st.markdown("*© 2026 Apeiron AI | 'Boundless Possibilities, Infinite Potential'*")
