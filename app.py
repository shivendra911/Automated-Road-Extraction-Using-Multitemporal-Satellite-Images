import base64
import io
import os
import json
import csv
import logging
import tempfile
import time
from datetime import datetime
from io import BytesIO

import streamlit as st
import tensorflow as tf
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps, ImageEnhance, ImageDraw, ImageFont
import numpy as np
import cv2
import folium
from folium.plugins import Draw, Fullscreen
from streamlit_folium import folium_static
from streamlit_drawable_canvas import st_canvas
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import plotly.graph_objects as go
from sklearn.metrics import jaccard_score, f1_score, confusion_matrix
from fpdf import FPDF
import google.generativeai as genai

# --------------------------------------------------
# Load GEMINI_API_KEY from external file
# Ensure gemini_config.py exists in the same directory with:
# GEMINI_API_KEY = "YOUR_KEY_HERE"
# --------------------------------------------------
try:
    import gemini_config
    GEMINI_API_KEY = gemini_config.GEMINI_API_KEY
except Exception as e:
    GEMINI_API_KEY = None
    st.error("Error loading Gemini API key from gemini_config.py.")

# --------------------------------------------------
# 1. Custom Layer: Ignore unsupported 'groups' parameter
# --------------------------------------------------
class CustomConv2DTranspose(tf.keras.layers.Conv2DTranspose):
    def __init__(self, *args, **kwargs):
        if 'groups' in kwargs:
            kwargs.pop('groups')
        super().__init__(*args, **kwargs)

# --------------------------------------------------
# 2. Model Loader Functions
# --------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_unet_first_model():
    try:
        model = tf.keras.models.load_model(
            "firstunet.h5",
            custom_objects={'Conv2DTranspose': CustomConv2DTranspose}
        )
        st.success("UNET (first) model loaded.")
        return model
    except Exception as e:
        st.error(f"Error loading UNET (first) model: {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_levircd_model():
    try:
        import sys, os as _os
        # Add project root and SAM-CD sub-project to sys.path so model imports resolve
        _project_root = _os.path.dirname(_os.path.abspath(__file__))
        _sam_cd_root = _os.path.join(_project_root, 'SAM-CD')
        for _p in [_project_root, _sam_cd_root]:
            if _p not in sys.path:
                sys.path.insert(0, _p)

        from models.SAM_CD import SAM_CD

        _fastsam_weights = _os.path.join(_sam_cd_root, 'models', 'FastSAM', 'FastSAM-x.pt')
        model = SAM_CD(
            num_embed=8,
            model_name=_fastsam_weights,
            device='cpu',
            conf=0.4,
            iou=0.9,
            imgsz=1024,
        )
        checkpoint = torch.load('Ssecond.pth', map_location=torch.device('cpu'))
        sd = checkpoint.get('state_dict', checkpoint)
        # strict=False: adapter/decoder weights load correctly;
        # backbone (frozen FastSAM) was not saved in the checkpoint — that's normal.
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            st.warning(f"SecondModel: {len(unexpected)} unexpected checkpoint keys.")
        # Manually set eval mode on all submodules by directly setting .training=False
        # This bypasses the FastSAM v8 eval() override that raises NotImplementedError
        for m in model.modules():
            if isinstance(m, nn.Module) and not isinstance(m, type(model.model)):
                m.training = False
        # Also set eval on the FastSAM's inner PyTorch model (not the ultralytics wrapper)
        if hasattr(model.model, 'model') and isinstance(model.model.model, nn.Module):
            nn.Module.eval(model.model.model)
        st.success(f"SecondModel (SAM_CD) loaded. {len(missing)} backbone keys use default init.")
        return model
    except Exception as e:
        st.error(f"Error loading SecondModel: {e}")
        return None

def load_dummy_model():
    class DummyModel:
        def predict(self, x):
            h, w = TARGET_SIZE
            return np.random.rand(1, h, w, 1)
    st.info("Dummy model loaded (random predictions).")
    return DummyModel()

# --------------------------------------------------
# 3. Global Target Size
# --------------------------------------------------
TARGET_SIZE = (256, 256)

# --------------------------------------------------
# 4. Utility Functions for Image Preprocessing
# --------------------------------------------------
def preprocess_image(image, target_size=TARGET_SIZE):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = ImageOps.fit(image, target_size, Image.LANCZOS)
    image_array = np.asarray(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image, image_array

def apply_image_enhancement(image, contrast_factor=1.2, brightness_factor=1.0):
    if image.mode != "RGB":
        image = image.convert("RGB")
    enhanced = ImageOps.autocontrast(image)
    if contrast_factor != 1.0:
        enhancer = ImageEnhance.Contrast(enhanced)
        enhanced = enhancer.enhance(contrast_factor)
    if brightness_factor != 1.0:
        enhancer = ImageEnhance.Brightness(enhanced)
        enhanced = enhancer.enhance(brightness_factor)
    return enhanced

def apply_noise_reduction(image_array, kernel_size=3):
    if kernel_size > 1:
        temp = (image_array[0] * 255).astype(np.uint8)
        blurred = cv2.medianBlur(temp, kernel_size)
        return np.expand_dims(blurred.astype(np.float32) / 255.0, axis=0)
    return image_array

# --------------------------------------------------
# 5. Model Prediction and Post-Processing Functions
# --------------------------------------------------
def predict_road(image_array, model):
    if model is not None:
        try:
            pred = model.predict(image_array)
            return np.squeeze(pred)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return np.random.rand(TARGET_SIZE[0], TARGET_SIZE[1])
    else:
        return np.random.rand(TARGET_SIZE[0], TARGET_SIZE[1])

def create_binary_mask(pred, threshold=0.5):
    return (pred > threshold).astype(np.uint8) * 255

def create_heatmap(pred, colormap='jet'):
    norm_pred = np.clip(pred, 0, 1)
    cmap = cm.get_cmap(colormap)
    heatmap = cmap(norm_pred)[..., :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    return heatmap

def create_overlay_blend(resized_image, heatmap_img, alpha=0.5):
    return Image.blend(resized_image.convert("RGBA"), heatmap_img.convert("RGBA"), alpha)

def create_overlay_cv2(resized_image, heatmap_img, alpha=0.5):
    if isinstance(resized_image, Image.Image):
        base = np.array(resized_image.convert("RGB"))
    else:
        base = resized_image
    if isinstance(heatmap_img, Image.Image):
        heat = np.array(heatmap_img.convert("RGB"))
    else:
        heat = heatmap_img
    overlay = cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)
    return Image.fromarray(overlay)

def plot_activation_histogram(pred):
    fig, ax = plt.subplots()
    ax.hist(pred.flatten(), bins=50, color='blue', alpha=0.7)
    ax.set_title("Activation Value Distribution")
    ax.set_xlabel("Activation Value")
    ax.set_ylabel("Frequency")
    return fig

def clean_mask(binary_mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed
def detect_changes(arr1, arr2, threshold=0.15):
    """
    Compare two same‑shaped arrays (normalized [0–1] or masks [0–255]) 
    and return a binary change mask plus the raw difference.
    """
    if arr1.shape != arr2.shape:
        raise ValueError("Arrays must be the same shape for change detection")
    diff = np.abs(arr2 - arr1)
    change_mask = (diff > threshold).astype(np.uint8) * 255
    return change_mask, diff

def visualize_changes(img1, img2, mask, highlight_color=(255, 0, 0)):
    # Remove any leading batch or channel dims so mask is (H, W)
    mask = np.squeeze(mask)
    # Convert PIL inputs to RGB arrays
    if isinstance(img1, Image.Image):
        img1 = np.array(img1.convert("RGB"))
    if isinstance(img2, Image.Image):
        img2 = np.array(img2.convert("RGB"))
    # Bring mask into 0–255 uint8 range
    if mask.max() <= 1:
        mask = (mask * 255).astype(np.uint8)
    else:
        mask = mask.astype(np.uint8)
    # Build a 3‑channel colored mask
    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    colored[mask > 0] = highlight_color
    # Blend—now both img and mask are (H, W, 3)
    ov1 = cv2.addWeighted(img1, 0.7, colored, 0.3, 0)
    ov2 = cv2.addWeighted(img2, 0.7, colored, 0.3, 0)
    return Image.fromarray(ov1), Image.fromarray(ov2)


# --------------------------------------------------
# 6. Utility: Convert Image to Bytes (for Downloads)
# --------------------------------------------------


# --------------------------------------------------
# 6. Utility: Convert Image to Bytes (for Downloads)
# --------------------------------------------------
def image_to_bytes(image, fmt="PNG"):
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()

# --------------------------------------------------
# 7. PDF Report Generation
# --------------------------------------------------
class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'Satellite Image Road Extraction Report', 0, 1, 'C')
        self.ln(10)
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')
    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)
    def chapter_body(self, body):
        self.set_font('Arial', '', 10)
        self.multi_cell(0, 5, body)
        self.ln()
    def add_image(self, img, w=None):
        if w is None:
            w = self.w / 2
        if isinstance(img, Image.Image):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                img.save(tmp, format='PNG')
                tmp_path = tmp.name
            self.image(tmp_path, x=None, y=None, w=w)
        else:
            self.image(img, x=None, y=None, w=w)

def generate_pdf_report(original_img, processed_img, metrics=None, analysis_text=None):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font('Arial', 'I', 10)
    pdf.cell(0, 10, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
    pdf.ln(5)
    pdf.chapter_title("Original Satellite Image")
    orig_bytes = BytesIO()
    original_img.save(orig_bytes, format='PNG')
    pdf.add_image(orig_bytes.getvalue())
    pdf.ln(10)
    pdf.chapter_title("Road Extraction Result")
    proc_bytes = BytesIO()
    processed_img.save(proc_bytes, format='PNG')
    pdf.add_image(proc_bytes.getvalue())
    pdf.ln(10)
    if metrics:
        pdf.chapter_title("Performance Metrics")
        metrics_text = ""
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                metrics_text += f"{key}: {value:.4f}\n"
            else:
                metrics_text += f"{key}: {value}\n"
        pdf.chapter_body(metrics_text)
        pdf.ln(5)
    if analysis_text:
        pdf.add_page()
        pdf.chapter_title("AI Analysis")
        pdf.chapter_body(analysis_text)
    return pdf

# --------------------------------------------------
# 8. Gemini API Integration
# --------------------------------------------------
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-1.5-flash')

def analyze_with_gemini(image, mask=None):
    if not GEMINI_API_KEY:
        return "Gemini API key not configured."
    try:
        image_bytes = BytesIO()
        image.save(image_bytes, format='PNG')
        image_bytes = image_bytes.getvalue()
        if mask is not None:
            mask_bytes = BytesIO()
            Image.fromarray(mask).save(mask_bytes, format='PNG')
            mask_bytes = mask_bytes.getvalue()
            prompt = ("Analyze the provided satellite image along with its road extraction mask. "
                      "Offer detailed insights on network quality, extraction accuracy, and actionable recommendations.")
            response = gemini_model.generate_content([
                prompt,
                {"mime_type": "image/png", "data": image_bytes},
                {"mime_type": "image/png", "data": mask_bytes}
            ])
        else:
            prompt = ("Analyze this satellite image with focus on terrain and road patterns. "
                      "Identify potential anomalies and provide actionable insights.")
            response = gemini_model.generate_content([
                prompt,
                {"mime_type": "image/png", "data": image_bytes}
            ])
        return response.text
    except Exception as e:
        return f"Error using Gemini API: {str(e)}"

def generate_ai_suggestion(image, mask, analysis_text, suggestion_type="road_extraction"):
    if not GEMINI_API_KEY:
        return "Gemini API key not configured."
    try:
        if suggestion_type == "road_extraction":
            image_bytes = BytesIO()
            image.save(image_bytes, format='PNG')
            mask_bytes = BytesIO()
            Image.fromarray(mask).save(mask_bytes, format='PNG')
            prompt = ("Given the satellite image and its corresponding road extraction mask, "
                      "generate 3-5 actionable recommendations to improve extraction accuracy and network analysis.")
            response = gemini_model.generate_content([
                prompt,
                {"mime_type": "image/png", "data": image_bytes.getvalue()},
                {"mime_type": "image/png", "data": mask_bytes.getvalue()}
            ])
            return response.text
        elif suggestion_type == "change_detection":
            image_bytes = BytesIO()
            image.save(image_bytes, format='PNG')
            mask_bytes = BytesIO()
            Image.fromarray(mask).save(mask_bytes, format='PNG')
            prompt = ("Analyze the change detection results and provide 3-5 recommendations regarding road network changes and land use adaptations.")
            response = gemini_model.generate_content([
                prompt,
                {"mime_type": "image/png", "data": image_bytes.getvalue()},
                {"mime_type": "image/png", "data": mask_bytes.getvalue()}
            ])
            return response.text
        else:
            prompt = "Provide 3-5 general recommendations for processing satellite imagery for road extraction."
            response = gemini_model.generate_content(prompt)
            return response.text
    except Exception as e:
        return f"Error generating AI suggestions: {str(e)}"

# --------------------------------------------------
# 9. Model Selection Setup in Session State
# --------------------------------------------------
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "UNET (first)"
if st.session_state.selected_model == "UNET (first)":
    if 'unet_first_model' not in st.session_state:
        st.session_state.unet_first_model = load_unet_first_model()
if 'levircd_model' not in st.session_state:
    st.session_state.levircd_model = load_levircd_model()
if 'dummy_model' not in st.session_state:
    st.session_state.dummy_model = load_dummy_model()

# --------------------------------------------------
# 10. App Layout and Model Selection in Sidebar
# --------------------------------------------------
st.title("🛰️ Satellite Image Road Extraction and Analysis")
with st.sidebar:
    st.header("Model Selection")
    model_choice = st.radio(
        "Select Model",
        ["UNET (first)", "SecondModel", "Dummy Model"],
        key="model_choice"
    )
    st.session_state.selected_model = model_choice
    if model_choice == "UNET (first)":
        if st.session_state.unet_first_model is None:
            st.error("UNET (first) model could not be loaded.")
        else:
            st.success("UNET (first) model loaded successfully.")
    elif model_choice == "SecondModel":
        if st.session_state.levircd_model is None:
            st.error("SecondModel could not be loaded.")
        else:
            st.success("SecondModel loaded successfully.")
    else:
        st.success("Dummy model selected (random predictions).")

# Additional sidebar for navigation
st.sidebar.markdown("## Navigation")
st.sidebar.markdown("- Road Extraction\n- Change Detection\n- Map Integration\n- Batch Processing\n- AI Analysis")
st.sidebar.markdown("---")
if GEMINI_API_KEY:
    st.sidebar.success("Gemini API key loaded successfully!")
else:
    st.sidebar.error("Gemini API key not configured.")

# --------------------------------------------------
# 11. Main Tabs for Functionality
# --------------------------------------------------
tabs = st.tabs(["Road Extraction", "Change Detection", "Map Integration", "Batch Processing", "AI Analysis"])

# -------------------------- Road Extraction Tab --------------------------
with tabs[0]:
    st.header("Road Extraction")
    st.write("Upload a satellite image to extract its road network. AI analysis is performed automatically after processing.")
    uploaded_file = st.file_uploader("Choose a satellite image", type=["jpg", "jpeg", "png", "tif", "tiff"], key="road_uploader")
    if uploaded_file is not None:
        try:
            original_image = Image.open(uploaded_file)
            st.image(original_image, caption="Uploaded Image", use_container_width=True)
            resized_image, processed_array = preprocess_image(original_image, TARGET_SIZE)
            threshold = st.slider("Binary Mask Threshold", 0.0, 1.0, 0.5, step=0.01)
            alpha = st.slider("Overlay Transparency", 0.0, 1.0, 0.5, step=0.05)
            show_raw_activation = st.checkbox("Show Raw Activation (Grayscale)", value=False)
            apply_morph = st.checkbox("Apply Morphological Filtering to Binary Mask", value=False)
            if apply_morph:
                kernel_size = st.slider("Morphological Kernel Size", 1, 10, 3, step=1)
            if st.button("Process Image", key="process_road"):
                with st.spinner("Processing image..."):
                    if st.session_state.selected_model == "UNET (first)":
                        current_model = st.session_state.unet_first_model
                        activation = predict_road(processed_array, current_model)
                        overlay_func = create_overlay_blend
                    elif st.session_state.selected_model == "SecondModel":
                        current_model = st.session_state.levircd_model
                        activation = predict_road(processed_array, current_model)
                        overlay_func = create_overlay_cv2
                    else:
                        current_model = st.session_state.dummy_model
                        activation = predict_road(processed_array, current_model)
                        overlay_func = create_overlay_cv2
                    binary_mask = create_binary_mask(activation, threshold)
                    if apply_morph:
                        binary_mask = clean_mask(binary_mask, kernel_size)
                    binary_mask_img = Image.fromarray(binary_mask)
                    heatmap_arr = create_heatmap(activation, colormap='jet')
                    heatmap_img = Image.fromarray(heatmap_arr)
                    overlay_img = overlay_func(resized_image, heatmap_img, alpha)
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.subheader("Binary Mask")
                        st.image(binary_mask_img, use_container_width=True)
                        st.download_button("Download Mask", data=image_to_bytes(binary_mask_img),
                                           file_name="mask.png", mime="image/png")
                    with col2:
                        st.subheader("Activation Heatmap")
                        st.image(heatmap_img, use_container_width=True)
                        st.download_button("Download Heatmap", data=image_to_bytes(heatmap_img),
                                           file_name="heatmap.png", mime="image/png")
                    with col3:
                        st.subheader("Overlay")
                        st.image(overlay_img, use_container_width=True)
                        st.download_button("Download Overlay", data=image_to_bytes(overlay_img),
                                           file_name="overlay.png", mime="image/png")
                    if show_raw_activation:
                        raw_activation = (activation * 255).astype(np.uint8)
                        raw_activation_img = Image.fromarray(raw_activation)
                        st.subheader("Raw Activation (Grayscale)")
                        st.image(raw_activation_img, use_container_width=True)
                        st.download_button("Download Raw Activation", data=image_to_bytes(raw_activation_img),
                                           file_name="raw_activation.png", mime="image/png")
                    hist_fig = plot_activation_histogram(activation)
                    st.subheader("Activation Histogram")
                    st.pyplot(hist_fig)
                    
                    # Direct AI analysis after image processing
                    if GEMINI_API_KEY:
                        analysis_result = analyze_with_gemini(original_image, binary_mask)
                        st.markdown("### AI-Generated Analysis")
                        st.write(analysis_result)
        except Exception as e:
            st.error(f"Error processing image: {e}")

# -------------------------- Change Detection Tab --------------------------
# with tabs[1]:
#     st.header("Change Detection")
#     st.write("Upload two satellite images taken at different times to detect changes in road infrastructure. AI analysis is performed automatically.")
#     col1, col2 = st.columns(2)
#     with col1:
#         st.subheader("Earlier Image")
#         earlier_file = st.file_uploader("Upload earlier image", type=["jpg", "jpeg", "png", "tif", "tiff"], key="earlier_img")
#         earlier_image = Image.open(earlier_file) if earlier_file is not None else None
#         if earlier_image:
#             st.image(earlier_image, caption="Earlier Image", use_container_width=True)
#     with col2:
#         st.subheader("Later Image")
#         later_file = st.file_uploader("Upload later image", type=["jpg", "jpeg", "png", "tif", "tiff"], key="later_img")
#         later_image = Image.open(later_file) if later_file is not None else None
#         if later_image:
#             st.image(later_image, caption="Later Image", use_container_width=True)
#     with st.sidebar:
#         st.header("Change Detection Parameters")
#         change_threshold = st.slider("Change Sensitivity", 0.05, 0.5, 0.15, 0.01)
#         change_visualization = st.selectbox("Visualization Method", ["Overlay", "Side-by-Side", "Difference"])
#         with st.expander("Advanced Options"):
#             cd_preprocessing = st.checkbox("Apply Preprocessing", value=True)
#             extract_roads_first = st.checkbox("Extract Roads Before Comparison", value=True)
#             highlight_color = st.color_picker("Highlight Color", "#FF0000")
#             generate_cd_suggestions = st.checkbox("Generate AI Suggestions", value=(GEMINI_API_KEY is not None))
#     if earlier_image is not None and later_image is not None:
#         if st.button("Detect Changes"):
#             try:
#                 with st.spinner("Detecting changes..."):
#                     if cd_preprocessing:
#                         earlier_image = apply_image_enhancement(earlier_image)
#                         later_image = apply_image_enhancement(later_image)
#                     resized_earlier, earlier_array = preprocess_image(earlier_image, TARGET_SIZE)
#                     resized_later, later_array = preprocess_image(later_image, TARGET_SIZE)
#                     if extract_roads_first and st.session_state.levircd_model is not None:
#                         earlier_pred = predict_road(earlier_array, st.session_state.levircd_model)
#                         later_pred = predict_road(later_array, st.session_state.levircd_model)
#                         earlier_mask = create_binary_mask(earlier_pred, 0.5)
#                         later_mask = create_binary_mask(later_pred, 0.5)
#                         change_mask, diff = detect_changes(np.expand_dims(earlier_mask/255.0, 0),
#                                                            np.expand_dims(later_mask/255.0, 0), change_threshold)
#                     else:
#                         change_mask, diff = detect_changes(earlier_array, later_array, change_threshold)
#                     if change_visualization == "Overlay":
#                         overlay1, overlay2 = visualize_changes(resized_earlier, resized_later, change_mask)
#                         colX, colY = st.columns(2)
#                         with colX:
#                             st.subheader("Changes on Earlier Image")
#                             st.image(overlay1, use_container_width=True)
#                             st.download_button("Download", data=image_to_bytes(overlay1), file_name="earlier_with_changes.png", mime="image/png")
#                         with colY:
#                             st.subheader("Changes on Later Image")
#                             st.image(overlay2, use_container_width=True)
#                             st.download_button("Download", data=image_to_bytes(overlay2), file_name="later_with_changes.png", mime="image/png")
#                     elif change_visualization == "Side-by-Side":
#                         st.subheader("Side-by-Side Comparison")
#                         colA, colB, colC = st.columns(3)
#                         with colA:
#                             st.image(resized_earlier, caption="Earlier", use_container_width=True)
#                         with colB:
#                             st.image(resized_later, caption="Later", use_container_width=True)
#                         with colC:
#                             change_mask_colored = np.zeros((change_mask.shape[0], change_mask.shape[1], 3), dtype=np.uint8)
#                             r, g, b = tuple(int(highlight_color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
#                             change_mask_colored[change_mask > 0] = [r, g, b]
#                             st.image(change_mask_colored, caption="Detected Changes", use_container_width=True)
#                             st.download_button("Download Change Mask", data=image_to_bytes(Image.fromarray(change_mask_colored)), file_name="change_mask.png", mime="image/png")
#                     else:
#                         diff_img = np.abs(np.array(resized_later) - np.array(resized_earlier)).astype(np.uint8)
#                         diff_heatmap = cv2.applyColorMap(cv2.cvtColor(diff_img, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_JET)
#                         st.subheader("Difference Map")
#                         st.image(diff_heatmap, caption="Difference Map", use_container_width=True)
#                         st.download_button("Download Difference Map", data=image_to_bytes(Image.fromarray(diff_heatmap)), file_name="difference_map.png", mime="image/png")
#                     change_percentage = np.sum(change_mask > 0) / (change_mask.shape[0]*change_mask.shape[1]) * 100
#                     st.subheader("Change Statistics")
#                     st.write(f"Percentage of area changed: {change_percentage:.2f}%")
#                     st.write(f"Total pixels changed: {np.sum(change_mask > 0)} out of {change_mask.size}")
                    
#                     # Direct AI analysis for change detection using the later image:
#                     if GEMINI_API_KEY:
#                         analysis_result = analyze_with_gemini(resized_later)
#                         st.markdown("### AI-Generated Analysis for Change Detection")
#                         st.write(analysis_result)
#             except Exception as e:
#                 st.error(f"Error processing change detection: {e}")

# -------------------------- Change Detection Tab --------------------------
with tabs[1]:
    st.header("Change Detection")
    st.write("Upload two satellite images taken at different times to detect changes in road infrastructure. Alerts & UNET enabled.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Earlier Image")
        earlier_file = st.file_uploader("Upload earlier image", type=["jpg","jpeg","png","tif","tiff"], key="earlier_img")
        earlier_image = Image.open(earlier_file) if earlier_file else None
        if earlier_image:
            st.image(earlier_image, caption="Earlier Image", use_container_width=True)

    with col2:
        st.subheader("Later Image")
        later_file = st.file_uploader("Upload later image", type=["jpg","jpeg","png","tif","tiff"], key="later_img")
        later_image = Image.open(later_file) if later_file else None
        if later_image:
            st.image(later_image, caption="Later Image", use_container_width=True)

    # Sidebar controls for change detection and alerts
    with st.sidebar:
        st.header("Change Detection Parameters")
        change_threshold = st.slider("Change Sensitivity", 0.05, 0.5, 0.15, 0.01)
        alert_threshold = st.slider("Alert Threshold (%)", 0.0, 100.0, 0.1, 0.01)

        visualization = st.selectbox("Visualization Method", ["Overlay", "Side-by-Side", "Difference"], key="cd_vis")
        with st.expander("Advanced Options"):
            cd_preprocess = st.checkbox("Apply Preprocessing", value=True)
            highlight_color = st.color_picker("Highlight Color", "#FF0000")
            generate_cd_suggestions = st.checkbox("Generate AI Suggestions", value=(GEMINI_API_KEY is not None))

    if earlier_image and later_image and st.button("Detect Changes", key="detect_changes"):
        # Optional enhancement
        if cd_preprocess:
            earlier_image = apply_image_enhancement(earlier_image)
            later_image = apply_image_enhancement(later_image)

        # Resize & preprocess
        resized_earlier, arr_earlier = preprocess_image(earlier_image, TARGET_SIZE)
        resized_later, arr_later     = preprocess_image(later_image, TARGET_SIZE)

        # Always use UNET for mask generation
        pred1 = predict_road(arr_earlier, st.session_state.unet_first_model)
        pred2 = predict_road(arr_later,   st.session_state.unet_first_model)
        mask1 = create_binary_mask(pred1, 0.5)
        mask2 = create_binary_mask(pred2, 0.5)

        # Compute change mask
        change_mask, diff = detect_changes(
            np.expand_dims(mask1/255.0, 0),
            np.expand_dims(mask2/255.0, 0),
            change_threshold
        )
        # ensure mask is H×W, not 1×H×W
        change_mask = np.squeeze(change_mask)


        # Visualization
        if visualization == "Overlay":
            ov1, ov2 = visualize_changes(resized_earlier, resized_later, change_mask)
            st.image(ov1, caption="Earlier with Changes", use_container_width=True)
            st.image(ov2, caption="Later with Changes", use_container_width=True)
        elif visualization == "Side-by-Side":
            st.image(resized_earlier, caption="Earlier", use_container_width=True)
            st.image(resized_later,   caption="Later",   use_container_width=True)
            # colored mask
            colored = np.zeros((*change_mask.shape,3), dtype=np.uint8)
            rgb = tuple(int(highlight_color.lstrip('#')[i:i+2], 16) for i in (0,2,4))
            colored[change_mask>0] = rgb
            st.image(colored, caption="Detected Changes", use_container_width=True)
        else:
            diff_gray = (np.abs(np.array(resized_later) - np.array(resized_earlier))).astype(np.uint8)
            diff_map = cv2.applyColorMap(cv2.cvtColor(diff_gray, cv2.COLOR_RGB2GRAY), cv2.COLORMAP_JET)
            st.image(diff_map, caption="Difference Map", use_container_width=True)

                # Change statistics & alert
        pct = (change_mask > 0).sum() / change_mask.size * 100
        st.subheader("Change Statistics")
        st.write(f"Area changed: {pct:.2f}%")
        if pct > alert_threshold:
            alert_msg = f"⚠️ Alert: Change {pct:.2f}% exceeds threshold of {alert_threshold:.2f}%."
            # big red banner via HTML/CSS
            st.markdown(
                f"""
                <div style="
                    background-color: #B00020;
                    color: white;
                    padding: 20px;
                    border-radius: 8px;
                    text-align: center;
                    font-size: 24px;
                    font-weight: bold;
                    box-shadow: 0 0 10px rgba(0,0,0,0.5);
                    margin-top: 10px;
                ">
                    {alert_msg}
                </div>
                """,
                unsafe_allow_html=True
            )

        # AI suggestions (optional)
        if generate_cd_suggestions and GEMINI_API_KEY:
    # use the proper suggestion helper when passing suggestion_type
            suggestions = generate_ai_suggestion(
                later_image,
                change_mask,
                analysis_text="",
                suggestion_type="change_detection"
            )
            st.markdown("### AI-Generated Suggestions")
            st.write(suggestions)



# -------------------------- Map Integration Tab --------------------------
with tabs[2]:
    st.header("Map Integration")
    st.write("Visualize satellite imagery on interactive maps. Choose your preferred layer, draw areas, and export HD images of selected sections. AI analysis is provided directly based on your selection.")
    default_lat, default_lon = 31.2554, 75.7049
    col1, col2 = st.columns(2)
    with col1:
        latitude = st.number_input("Latitude", value=default_lat, format="%.6f")
        longitude = st.number_input("Longitude", value=default_lon, format="%.6f")
    with col2:
        location_search = st.text_input("Search Location (optional)")
        if location_search and st.button("Search"):
            st.info(f"Searching for: {location_search}")
            st.success("Location found! (Placeholder)")
    st.subheader("Select Map Layer")
    map_layer = st.selectbox("Map Style", ["Satellite", "Road", "Terrain", "Toner", "Watercolor", "Positron", "Dark_Matter"], index=0)
    tiles_dict = {
        "Satellite": "Esri.WorldImagery",
        "Road": "Esri.WorldStreetMap",
        "Terrain": "Stamen Terrain",
        "Toner": "Stamen Toner",
        "Watercolor": "Stamen Watercolor",
        "Positron": "CartoDB Positron",
        "Dark_Matter": "CartoDB Dark_Matter"
    }
    m = folium.Map(location=[latitude, longitude], zoom_start=13, tiles=tiles_dict[map_layer])
    Draw(export=True).add_to(m)
    Fullscreen().add_to(m)
    
    st.subheader("Draw or Capture Area")
    capture_method = st.radio("Capture Method", ["Draw on Map", "Use Coordinates", "Upload GeoTIFF"])
    if capture_method == "Use Coordinates":
        st.write("Enter Bounding Box Coordinates:")
        north = st.number_input("North Latitude", value=latitude+0.01, format="%.6f")
        south = st.number_input("South Latitude", value=latitude-0.01, format="%.6f")
        east = st.number_input("East Longitude", value=longitude+0.01, format="%.6f")
        west = st.number_input("West Longitude", value=longitude-0.01, format="%.6f")
    elif capture_method == "Upload GeoTIFF":
        geo_image = st.file_uploader("Upload GeoTIFF", type=["tif", "tiff"], key="geo_image_uploader")
        if geo_image:
            st.image(Image.open(geo_image), caption="Uploaded GeoTIFF", width=400)
    folium_static(m, width=900, height=500)
    
    # Function to generate a high-definition placeholder image
    def generate_hd_placeholder():
        hd_image = Image.new("RGB", (1920, 1080), color=(10, 10, 10))
        draw = ImageDraw.Draw(hd_image)
        font = ImageFont.load_default()
        draw.text((50, 50), "HD Image of Selected Area\n(Placeholder)", fill=(255, 255, 255), font=font)
        return hd_image
    
    st.subheader("Actions")
    colA, colB, colC, colD = st.columns(4)
    with colA:
        if st.button("Export Selected Area"):
            hd_image = generate_hd_placeholder()
            st.image(hd_image, caption="HD Export Preview", use_container_width=True)
            st.download_button("Download HD Image", data=image_to_bytes(hd_image), file_name="hd_selected_area.png", mime="image/png")
    with colB:
        if st.button("Extract Roads from Selected Area"):
            st.info("Processing selected area... (Placeholder for map-based extraction)")
            st.success("Road extraction complete! (Placeholder)")
    with colC:
        if st.button("Export GeoJSON of Selected Area"):
            geojson_str = json.dumps({"type": "FeatureCollection", "features": []}, indent=4)
            st.download_button("Download GeoJSON", data=geojson_str, file_name="selected_area.geojson", mime="application/json")
    with colD:
        if st.button("Analyze Map Section"):
            hd_image = generate_hd_placeholder()
            if GEMINI_API_KEY:
                analysis_result = analyze_with_gemini(hd_image)
                st.markdown("### AI-Generated Analysis for Map Section")
                st.write(analysis_result)
            else:
                st.error("Gemini API key not configured.")

# -------------------------- Batch Processing Tab --------------------------
with tabs[3]:
    st.header("Batch Processing")
    st.write("Upload multiple satellite images for batch road extraction.")
    BATCH_FOLDER = "batch_processing"
    os.makedirs(BATCH_FOLDER, exist_ok=True)
    batch_files = st.file_uploader("Upload multiple images", type=["jpg", "jpeg", "png", "tif", "tiff"], accept_multiple_files=True, key="batch_files")
    with st.sidebar:
        st.header("Batch Options")
        batch_threshold = st.slider("Binary Mask Threshold", 0.0, 1.0, 0.5, 0.01, key="batch_thresh")
        batch_colormap = st.selectbox("Colormap", ["jet", "viridis", "plasma", "inferno", "magma", "cividis"], key="batch_cmap")
        output_format = st.selectbox("Output Format", ["PNG", "JPEG", "TIFF"])
        create_batch_report = st.checkbox("Create Consolidated Report", value=True)
    processed_images = []
    if batch_files:
        if st.button("Process All Images"):
            progress_bar = st.progress(0)
            total = len(batch_files)
            for idx, file in enumerate(batch_files):
                try:
                    img = Image.open(file)
                    resized_img, arr = preprocess_image(img, TARGET_SIZE)
                    activation = predict_road(arr, st.session_state.levircd_model)
                    binary_mask = create_binary_mask(activation, batch_threshold)
                    heatmap_arr = create_heatmap(activation, batch_colormap)
                    heatmap_img = Image.fromarray(heatmap_arr)
                    overlay_img = create_overlay_cv2(resized_img, heatmap_img, 0.5)
                    filename = os.path.splitext(file.name)[0]
                    mask_path = os.path.join(BATCH_FOLDER, f"{filename}_mask.{output_format.lower()}")
                    overlay_path = os.path.join(BATCH_FOLDER, f"{filename}_overlay.{output_format.lower()}")
                    binary_mask_img = Image.fromarray(binary_mask)
                    binary_mask_img.save(mask_path)
                    overlay_img.save(overlay_path)
                    processed_images.append({"name": file.name, "overlay": overlay_img})
                except Exception as e:
                    st.error(f"Error processing {file.name}: {e}")
                progress_bar.progress(int(((idx+1)/total)*100))
            st.success(f"Processed {len(processed_images)} images.")
            st.subheader("Results Gallery")
            cols = st.columns(3)
            for i, result in enumerate(processed_images):
                with cols[i % 3]:
                    st.image(result["overlay"], caption=result["name"], use_container_width=True)
            if create_batch_report and processed_images:
                st.subheader("Batch Processing Report")
                pdf = PDF()
                pdf.add_page()
                pdf.set_font('Arial', 'B', 16)
                pdf.cell(0, 10, "Batch Processing Report", 0, 1, 'C')
                pdf.set_font('Arial', 'I', 10)
                pdf.cell(0, 10, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
                pdf.ln(5)
                pdf.set_font('Arial', 'B', 12)
                pdf.cell(0, 10, "Processing Parameters", 0, 1)
                pdf.set_font('Arial', '', 10)
                pdf.multi_cell(0, 5, f"Threshold: {batch_threshold}\nColormap: {batch_colormap}\nOutput Format: {output_format}")
                pdf.ln(5)
                pdf.set_font('Arial', 'B', 12)
                pdf.cell(0, 10, "Processing Results", 0, 1)
                for result in processed_images:
                    pdf.set_font('Arial', 'B', 11)
                    pdf.cell(0, 8, result["name"], 0, 1)
                    img_bytes = BytesIO()
                    result["overlay"].save(img_bytes, format='PNG')
                    pdf.image(img_bytes.getvalue(), w=pdf.w/2)
                    pdf.ln(5)
                pdf_bytes = BytesIO()
                pdf.output(pdf_bytes)
                pdf_bytes = pdf_bytes.getvalue()
                st.download_button("Download Batch Report", data=pdf_bytes, file_name="batch_processing_report.pdf", mime="application/pdf")

# -------------------------- AI Analysis Tab --------------------------
with tabs[4]:
    st.header("Advanced AI Analysis")
    st.write("Upload a satellite image for AI analysis and select an analysis type. The analysis is provided directly upon upload.")
    ai_image_file = st.file_uploader("Choose an image for AI Analysis", type=["jpg", "jpeg", "png", "tif", "tiff"], key="ai_image")
    analysis_type = st.selectbox("Select Analysis Type", ["Road Network Optimization", "Environmental Impact", "Infrastructure Planning"])
    if ai_image_file is not None:
        ai_image = Image.open(ai_image_file)
        st.image(ai_image, caption="Image for AI Analysis", use_container_width=True)
        # Immediately perform AI analysis when an image is uploaded.
        with st.spinner("Performing AI Analysis..."):
            analysis_result = analyze_with_gemini(ai_image)
            st.markdown("### AI-Generated Analysis")
            st.write(analysis_result)
    elif analysis_type and GEMINI_API_KEY:
        if st.button("Analyze Based on Type"):
            with st.spinner("Performing AI Analysis..."):
                prompt = f"Provide detailed analysis and actionable insights for {analysis_type.lower()} based on typical satellite images."
                response = gemini_model.generate_content(prompt)
                st.markdown("### AI-Generated Analysis")
                st.write(response.text)

# --------------------------------------------------
# Footer and Model Status in Sidebar
# --------------------------------------------------
st.markdown("---")
st.markdown("🛰️ Satellite Image Road Extraction and Analysis | Developed with Streamlit")
with st.sidebar:
    st.subheader("Model Status")
    if st.session_state.selected_model == "UNET (first)":
        st.info("Using UNET (first) model.")
    elif st.session_state.selected_model == "SecondModel":
        st.info("Using SecondMOdel for change detection model.")
    else:
        st.info("Using Dummy model.")
st.write("Current Working Directory:", os.getcwd())
