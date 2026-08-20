"""
Diabetic Retinopathy Detection — Streamlit Frontend
Loads a trained HybridDRModel (EfficientNet-B4 + ViT-Base/16 fusion) and
serves predictions with Grad-CAM, ViT attention rollout, and SHAP explanations.

Run with:
    streamlit run app.py
"""

import io
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import matplotlib.cm as cm
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="DR Detection", layout="wide")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 512  # matches the shape test in model.py: torch.randn(2, 3, 512, 512)

CLASS_NAMES = [
    "0 — No DR",
    "1 — Mild NPDR",
    "2 — Moderate NPDR",
    "3 — Severe NPDR",
    "4 — Proliferative DR",
]

# ImageNet normalization (both backbones are timm models pretrained on ImageNet).
# If your train.py used different stats (e.g. dataset-specific mean/std from
# dataset_stats.json), swap these two lines to match exactly.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------
# Model definition — copied exactly from your model.py so state_dict keys match
# ----------------------------------------------------------------------------
class HybridDRModel(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3):
        super().__init__()
        self.eff = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0)
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        self.fusion = nn.Sequential(
            nn.Linear(1792 + 768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x_vit = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        f1 = self.eff(x)       # [B, 1792]
        f2 = self.vit(x_vit)   # [B, 768]
        return self.fusion(torch.cat([f1, f2], dim=1))  # [B, num_classes]


# ----------------------------------------------------------------------------
# Model loading (cached so it only happens once per session)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model weights...")
def load_model(checkpoint_bytes: bytes):
    model = HybridDRModel(num_classes=5)
    buffer = io.BytesIO(checkpoint_bytes)
    ckpt = torch.load(buffer, map_location=DEVICE)

    # Handle checkpoints saved either as a raw state_dict or wrapped in a dict
    # (e.g. {"model_state_dict": ..., "epoch": ..., "optimizer_state_dict": ...})
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    return model, missing, unexpected


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    """PIL image -> normalized [1, 3, 512, 512] tensor on DEVICE."""
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0  # [H, W, 3]
    arr = (arr - np.array(NORM_MEAN)) / np.array(NORM_STD)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    return tensor.to(DEVICE)


def denorm_for_display(tensor: torch.Tensor) -> np.ndarray:
    """[1,3,H,W] normalized tensor -> [H,W,3] uint8 RGB for overlaying."""
    arr = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(NORM_STD) + np.array(NORM_MEAN)
    arr = np.clip(arr, 0, 1)
    return (arr * 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Grad-CAM on the EfficientNet-B4 branch
# ----------------------------------------------------------------------------
class GradCAM:
    """Hooks the last conv block of the EfficientNet branch and computes Grad-CAM
    with respect to the fused model's predicted class."""

    def __init__(self, model: HybridDRModel):
        self.model = model
        self.activations = None
        self.gradients = None
        # conv_head is the final 1x1 conv before global pooling in timm's EfficientNet
        target_layer = model.eff.conv_head
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, h, w]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_heatmap(base_img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    overlay = (base_img.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha)
    return np.clip(overlay, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Attention rollout on the ViT-Base/16 branch
# ----------------------------------------------------------------------------
def attention_rollout(model: HybridDRModel, input_tensor: torch.Tensor, discard_ratio: float = 0.9) -> np.ndarray:
    """Captures attention weights from every ViT block via a pre-hook on
    attn_drop (input to dropout = post-softmax attention), then rolls them out
    into a single [14, 14] patch-importance map, upsampled to image size."""
    attentions = []

    def hook(module, inputs):
        attentions.append(inputs[0].detach())

    handles = []
    for block in model.vit.blocks:
        handles.append(block.attn.attn_drop.register_forward_pre_hook(hook))

    with torch.no_grad():
        x_vit = F.interpolate(input_tensor, (224, 224), mode="bilinear", align_corners=False)
        model.vit(x_vit)

    for h in handles:
        h.remove()

    # Rollout: multiply attention matrices across layers, averaging heads and
    # adding an identity term for the residual connection at each block.
    result = torch.eye(attentions[0].size(-1)).to(DEVICE)
    for attn in attentions:
        attn_avg = attn.mean(dim=1)[0]  # average over heads -> [tokens, tokens]
        flat = attn_avg.flatten()
        n_discard = int(flat.size(0) * discard_ratio)
        thresh = flat.kthvalue(n_discard).values if n_discard > 0 else flat.min()
        attn_avg = torch.where(attn_avg < thresh, torch.zeros_like(attn_avg), attn_avg)
        identity = torch.eye(attn_avg.size(-1)).to(DEVICE)
        attn_avg = (attn_avg + identity) / 2
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        result = attn_avg @ result

    # Row 0 = CLS token's attention to all patch tokens (drop CLS-to-CLS entry)
    mask = result[0, 1:]
    grid_size = int(mask.numel() ** 0.5)  # 14 for a 224/16 ViT
    mask = mask.reshape(grid_size, grid_size).cpu().numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    return mask


# ----------------------------------------------------------------------------
# SHAP (gradient-based, on the fused model directly)
# ----------------------------------------------------------------------------
def compute_shap(model: HybridDRModel, input_tensor: torch.Tensor, class_idx: int, n_samples: int = 20):
    import shap

    background = torch.zeros((4, 3, IMG_SIZE, IMG_SIZE)).to(DEVICE)  # neutral baseline
    explainer = shap.GradientExplainer(model, background)
    shap_values = explainer.shap_values(input_tensor, nsamples=n_samples)

    # shap_values is a list (one array per class) or a single array depending
    # on shap version; normalize to a [H, W] map for the predicted class.
    if isinstance(shap_values, list):
        sv = shap_values[class_idx][0]
    else:
        sv = shap_values[0, ..., class_idx] if shap_values.ndim == 5 else shap_values[0]

    sv = np.abs(sv).sum(axis=0)  # sum across RGB channels -> [H, W]
    sv = (sv - sv.min()) / (sv.max() - sv.min() + 1e-8)
    return sv


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.title("🩺 Diabetic Retinopathy Detection")
st.caption("EfficientNet-B4 + ViT-Base/16 fusion model, with Grad-CAM / attention rollout / SHAP explainability")

with st.sidebar:
    st.header("1. Load model")
    ckpt_file = st.file_uploader("Model checkpoint (.pth)", type=["pth", "pt"])

    st.header("2. Upload fundus image")
    img_file = st.file_uploader("Fundus image", type=["png", "jpg", "jpeg", "tif", "tiff"])

    st.header("3. Explainability")
    run_gradcam = st.checkbox("Grad-CAM (EfficientNet branch)", value=True)
    run_rollout = st.checkbox("Attention rollout (ViT branch)", value=True)
    run_shap = st.checkbox("SHAP (slower)", value=False)

    predict_btn = st.button("Run prediction", type="primary", use_container_width=True)

if predict_btn:
    if ckpt_file is None:
        st.error("Please upload a model checkpoint (.pth) in the sidebar.")
        st.stop()
    if img_file is None:
        st.error("Please upload a fundus image in the sidebar.")
        st.stop()

    model, missing, unexpected = load_model(ckpt_file.getvalue())
    if missing:
        st.warning(f"{len(missing)} keys missing from checkpoint (using random init for those): "
                   f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        st.warning(f"{len(unexpected)} unexpected keys in checkpoint were ignored: "
                   f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    pil_img = Image.open(img_file)
    input_tensor = preprocess_image(pil_img)
    display_img = denorm_for_display(input_tensor)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.image(pil_img, caption="Uploaded fundus image", use_container_width=True)

    with col2:
        st.subheader("Prediction")
        st.markdown(f"### {CLASS_NAMES[pred_idx]}")
        st.markdown(f"Confidence: **{probs[pred_idx] * 100:.1f}%**")
        st.bar_chart({name: float(p) for name, p in zip(CLASS_NAMES, probs)})

    st.divider()
    st.subheader("Explainability")

    tabs_needed = [name for name, flag in
                   [("Grad-CAM", run_gradcam), ("Attention Rollout", run_rollout), ("SHAP", run_shap)]
                   if flag]

    if not tabs_needed:
        st.info("Enable at least one explainability method in the sidebar to see visualizations.")
    else:
        tabs = st.tabs(tabs_needed)
        tab_idx = 0

        if run_gradcam:
            with tabs[tab_idx]:
                with st.spinner("Computing Grad-CAM..."):
                    gradcam = GradCAM(model)
                    cam = gradcam.generate(input_tensor, pred_idx)
                    overlay = overlay_heatmap(display_img, cam)
                st.image(overlay, caption=f"Grad-CAM for '{CLASS_NAMES[pred_idx]}' (EfficientNet branch)",
                          use_container_width=True)
                st.caption("Warmer regions contributed more to the predicted grade, "
                           "according to the EfficientNet-B4 backbone.")
            tab_idx += 1

        if run_rollout:
            with tabs[tab_idx]:
                with st.spinner("Computing attention rollout..."):
                    mask = attention_rollout(model, input_tensor)
                    overlay = overlay_heatmap(display_img, mask)
                st.image(overlay, caption="ViT attention rollout (which patches the ViT branch attended to)",
                          use_container_width=True)
                st.caption("Shows cumulative attention from the CLS token across all transformer layers.")
            tab_idx += 1

        if run_shap:
            with tabs[tab_idx]:
                with st.spinner("Computing SHAP values (this can take a minute)..."):
                    try:
                        sv_map = compute_shap(model, input_tensor, pred_idx)
                        overlay = overlay_heatmap(display_img, sv_map)
                        st.image(overlay, caption=f"SHAP importance for '{CLASS_NAMES[pred_idx]}'",
                                  use_container_width=True)
                        st.caption("Pixel-level attribution from GradientExplainer, summed across RGB channels.")
                    except Exception as e:
                        st.error(f"SHAP computation failed: {e}")
            tab_idx += 1
else:
    st.info("Upload a checkpoint and an image in the sidebar, then click **Run prediction**.")
