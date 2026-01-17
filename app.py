import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# --- Step 1: Define Model Architecture and Helper Functions ---
# (Copied directly from your inference script)

@st.cache_resource
def get_aneurysm_cnn_model():
    """Defines the 3D CNN model architecture."""
    # Class definition remains the same
    class Aneurysm3DCNN(nn.Module):
        def __init__(self, num_classes=1, dropout=0.3):
            super(Aneurysm3DCNN, self).__init__()
            self.conv1 = nn.Sequential(nn.Conv3d(1, 32, 3, 1, 1), nn.BatchNorm3d(32), nn.ReLU(True))
            self.pool1 = nn.MaxPool3d(2, 2)
            self.conv2 = nn.Sequential(nn.Conv3d(32, 64, 3, 1, 1), nn.BatchNorm3d(64), nn.ReLU(True))
            self.pool2 = nn.MaxPool3d(2)
            self.conv3 = nn.Sequential(nn.Conv3d(64, 128, 3, 1, 1), nn.BatchNorm3d(128), nn.ReLU(True))
            self.conv4 = nn.Sequential(nn.Conv3d(128, 128, 3, 1, 1), nn.BatchNorm3d(128), nn.ReLU(True))
            self.pool3 = nn.MaxPool3d(2)
            self.conv5 = nn.Sequential(nn.Conv3d(128, 256, 3, 1, 1), nn.BatchNorm3d(256), nn.ReLU(True))
            self.global_pool = nn.AdaptiveAvgPool3d(1)
            self.fc1 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(True), nn.Dropout(dropout))
            self.output = nn.Linear(128, num_classes)
        def forward(self, x):
            x = self.pool1(self.conv1(x))
            x = self.pool2(self.conv2(x))
            x = self.pool3(self.conv4(self.conv3(x)))
            x = self.global_pool(self.conv5(x))
            x = x.view(x.size(0), -1)
            x = self.fc1(x)
            x = self.output(x)
            return x
    return Aneurysm3DCNN()

def gradcam_3d(model, x, device):
    """Computes the 3D Grad-CAM heatmap."""
    # Function remains the same
    model.eval()
    x = x.to(device)
    x.requires_grad_(True)
    feats, grads = {}, {}
    def fwd_hook(m, i, o): feats['conv5'] = o
    def bwd_hook(m, gi, go): grads['conv5'] = go[0]
    h1 = model.conv5.register_forward_hook(fwd_hook)
    h2 = model.conv5.register_full_backward_hook(bwd_hook)
    logits = model(x)
    prob = torch.sigmoid(logits)
    model.zero_grad()
    prob.backward(torch.ones_like(prob))
    h1.remove(); h2.remove()
    A, G = feats['conv5'], grads['conv5']
    w = G.mean(dim=(2, 3, 4), keepdim=True)
    cam = (w * A).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam, size=x.shape[2:], mode='trilinear', align_corners=False)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return prob.detach().cpu().item(), cam.detach().cpu().numpy()[0, 0]

# --- Step 2: Main Inference Pipeline Function (Modified for Streamlit) ---

def run_full_scan_inference(volume, model, device, patch_size=64, depth=16, stride=32, prediction_threshold=0.5):
    """
    Scans a loaded 3D volume, finds the most suspicious patch, and generates Grad-CAM.
    This version is adapted to give feedback in Streamlit.
    """
    model.eval()
    
    # Per-volume normalization
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume) + 1e-6)
    Z, H, W = volume.shape
    st.info(f"Analyzing volume with shape: {Z} slices, {H} height, {W} width")

    all_predictions = []
    
    # Sliding window setup
    z_steps = range(0, Z - depth, stride)
    h_steps = range(0, H - patch_size, stride)
    w_steps = range(0, W - patch_size, stride)
    total_patches = len(z_steps) * len(h_steps) * len(w_steps)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    with torch.no_grad():
        patch_count = 0
        for z in z_steps:
            for y in h_steps:
                for x in w_steps:
                    patch = volume[z:z+depth, y:y+patch_size, x:x+patch_size]
                    patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(patch_tensor)
                    prob = torch.sigmoid(logits).item()
                    all_predictions.append({'prob': prob, 'coords': (z, y, x)})
                    
                    patch_count += 1
                    progress = patch_count / total_patches
                    progress_bar.progress(progress)
                    status_text.text(f"Scanning patch {patch_count}/{total_patches}...")

    status_text.text("Scanning complete!")
    progress_bar.empty()
    
    if not all_predictions:
        st.warning("No patches were processed. Check volume dimensions and stride.")
        return None

    best_patch_info = max(all_predictions, key=lambda p: p['prob'])
    max_prob = best_patch_info['prob']
    best_coords = best_patch_info['coords']
    
    st.success(f"Highest Aneurysm Probability Found: {max_prob:.4f}")
    st.write(f"Location of most suspicious patch (z, y, x): `{best_coords}`")

    if max_prob < prediction_threshold:
        st.info("Result: No significant aneurysm detected (highest probability is below threshold).")
        return None
    
    st.warning("Result: Suspicious region found! Generating visual explanation (Grad-CAM)...")
    z, y, x = best_coords
    best_patch = volume[z:z+depth, y:y+patch_size, x:x+patch_size]
    patch_tensor = torch.from_numpy(best_patch).unsqueeze(0).unsqueeze(0).to(device)
    
    _, grad_cam_heatmap = gradcam_3d(model, patch_tensor, device)
    
    return {
        "max_probability": max_prob,
        "best_patch_coords": best_coords,
        "best_patch": best_patch,
        "grad_cam_heatmap": grad_cam_heatmap,
    }

def visualize_inference_result(result):
    """Visualizes the output and displays it in Streamlit."""
    patch_data = result['best_patch']
    cam_data = result['grad_cam_heatmap']
    
    mid_slice_idx = patch_data.shape[0] // 2
    slices_to_viz = [mid_slice_idx - 1, mid_slice_idx, mid_slice_idx + 1]

    fig, axes = plt.subplots(len(slices_to_viz), 3, figsize=(12, 10))
    fig.suptitle("Visual Explanation of Most Suspicious Region", fontsize=16)

    for i, slice_idx in enumerate(slices_to_viz):
        axes[i, 0].imshow(patch_data[slice_idx], cmap='gray')
        axes[i, 0].set_title(f"Original (Slice {slice_idx})")
        axes[i, 0].axis('off')
        axes[i, 1].imshow(cam_data[slice_idx], cmap='hot')
        axes[i, 1].set_title("Grad-CAM Heatmap")
        axes[i, 1].axis('off')
        axes[i, 2].imshow(patch_data[slice_idx], cmap='gray')
        axes[i, 2].imshow(cam_data[slice_idx], cmap='hot', alpha=0.5)
        axes[i, 2].set_title("Overlay")
        axes[i, 2].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

# --- Step 3: Streamlit User Interface ---

st.set_page_config(layout="wide")
st.title("🧠 3D Brain Aneurysm Detection and Explainability")
st.write("Upload a pre-processed 3D brain scan in `.npy` format to run the inference pipeline.")

# --- Model Loading ---
MODEL_PATH = "best_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model(model_path, device):
    """Loads the trained model, cached for performance."""
    model = get_aneurysm_cnn_model().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model
    except FileNotFoundError:
        return None

model = load_model(MODEL_PATH, device)

if model is None:
    st.error(f"Model file not found at '{MODEL_PATH}'. Please make sure it's in the same directory as this script.")
else:
    st.success(f"Model `{MODEL_PATH}` loaded successfully onto `{device}`.")
    
    # --- File Uploader ---
    uploaded_file = st.file_uploader("Choose a .npy file", type=["npy"])

    if uploaded_file is not None:
        st.write("---")
        # To read the file content, we use np.load on the buffer
        try:
            volume = np.load(uploaded_file).astype(np.float32)
            
            # Use a spinner to show that the analysis is running
            with st.spinner("Analyzing scan... This may take several minutes depending on the scan size."):
                inference_result = run_full_scan_inference(
                    volume=volume,
                    model=model,
                    device=device,
                    prediction_threshold=0.5
                )

            st.write("---")
            if inference_result:
                fig = visualize_inference_result(inference_result)
                st.pyplot(fig)
            else:
                st.write("Analysis complete. No regions above the detection threshold were found.")

        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")