import json
import os
import tempfile
from pathlib import Path

# Configure Matplotlib non-interactive backend for Streamlit
os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

# Import existing repository components
from configs.config import BATCH_SIZE, DATASET_FOLD, MAGNIFICATION, SEED
from explainability import compute_spatial_saliency, denormalize_image, overlay_heatmap
from models.model import AdaptiveDINOv2KAN
from utils.transforms import val_transform
from utils.pdf_generator import generate_clinical_pdf_report

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    ROOT_DIR / "checkpoints" / "best_model.pth"
    if (ROOT_DIR / "checkpoints" / "best_model.pth").is_file()
    else ROOT_DIR / "checkpoints" / "smoke_test_best.pth"
)
OUTPUT_DIR = ROOT_DIR / "outputs"


# ==============================================================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# ==============================================================================
st.set_page_config(
    page_title="Adaptive-DINOv2-KAN | Research Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Research AI Custom CSS
CUSTOM_CSS = """
<style>
    /* Dark Slate & Deep Medical Theme */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Hide Streamlit default padding & header elements */
    header[data-testid="stHeader"] {
        background-color: transparent;
    }
    footer {
        visibility: hidden;
    }
    
    /* Card Styles */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(51, 65, 85, 0.8);
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: #38bdf8;
        transform: translateY(-2px);
    }
    
    /* Prediction Banner Cards */
    .banner-benign {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15), rgba(6, 78, 59, 0.3));
        border: 1px solid #10b981;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
    }
    .banner-malignant {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15), rgba(127, 29, 29, 0.3));
        border: 1px solid #ef4444;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
    }
    
    /* Badge styling */
    .badge-benign {
        background-color: #059669;
        color: #ffffff;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        letter-spacing: 0.05em;
        display: inline-block;
    }
    .badge-malignant {
        background-color: #dc2626;
        color: #ffffff;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        letter-spacing: 0.05em;
        display: inline-block;
    }
    
    /* Architecture Flow Card */
    .flow-node {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid #38bdf8;
        border-radius: 10px;
        padding: 0.75rem;
        text-align: center;
        font-weight: 600;
        color: #38bdf8;
    }
    
    /* Disclaimer Card */
    .disclaimer-box {
        background: rgba(30, 41, 59, 0.5);
        border-left: 4px solid #f59e0b;
        padding: 1rem;
        border-radius: 6px;
        font-size: 0.875rem;
        color: #cbd5e1;
        margin-top: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# 2. MODEL LOADING & INFERENCE CACHING
# ==============================================================================
@st.cache_resource
def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@st.cache_resource
def load_trained_model(checkpoint_path):
    """Loads the AdaptiveDINOv2KAN model once per application session."""
    device = get_device()
    model = AdaptiveDINOv2KAN(freeze_backbone=True).to(device)

    chk_path = Path(checkpoint_path)
    if not chk_path.is_file():
        return None, f"Checkpoint file '{checkpoint_path}' not found."

    try:
        state = torch.load(chk_path, map_location=device)
        state_dict = state.get("model_state_dict", state)
        model.load_state_dict(state_dict)
        model.eval()
        return model, None
    except Exception as e:
        return None, f"Failed to load checkpoint state dict: {e}"


def run_pipeline_inference(pil_img, model, device):
    """
    Executes existing preprocessing, model evaluation, and saliency calculation.
    Returns structured analysis payload.
    """
    # 1. Preprocess using existing val_transform
    img_tensor = val_transform(pil_img).unsqueeze(0).to(device)

    # 2. Forward pass with full details inspectability API
    with torch.no_grad():
        details = model(img_tensor, return_details=True)
        _, patch_tokens = model.feature_extractor(img_tensor, return_patch_tokens=True)

    logits = details["logits"]
    probs = torch.softmax(logits, dim=1)[0]
    pred_class_id = torch.argmax(logits, dim=1).item()
    confidence = probs[pred_class_id].item() * 100.0

    class_names = ["Benign", "Malignant"]
    predicted_class = class_names[pred_class_id]

    # 3. Compute XAI saliency overlay and top channel attention
    att_weights = details["attention_weights"]  # (1, 768)
    rgb_img = denormalize_image(img_tensor[0])
    saliency_map = compute_spatial_saliency(patch_tokens, att_weights)
    heatmap_overlay = overlay_heatmap(rgb_img, saliency_map)

    top_indices = torch.topk(att_weights[0], k=15).indices.cpu().numpy()
    top_values = att_weights[0][top_indices].cpu().numpy()

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "prob_benign": float(probs[0].item() * 100.0),
        "prob_malignant": float(probs[1].item() * 100.0),
        "rgb_img": rgb_img,
        "saliency_map": saliency_map,
        "heatmap_overlay": heatmap_overlay,
        "top_indices": top_indices,
        "top_values": top_values,
        "fusion_weights": details["fusion_weights"].cpu().numpy(),
    }


# ==============================================================================
# 3. SIDEBAR NAVIGATION & SYSTEM METADATA
# ==============================================================================
def render_sidebar():
    st.sidebar.title("🔬 Adaptive-DINOv2-KAN")
    st.sidebar.caption("Explainable Histopathology AI")

    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "🔬 Image Analysis",
            "💡 Explainability (XAI)",
            "🏛️ Model Architecture",
            "📈 Evaluation Metrics",
            "🧪 Ablation Study",
            "🖼️ Sample Predictions",
            "ℹ️ About",
        ],
        index=0,
    )

    st.sidebar.markdown("---")

    # System Status Card
    device = get_device()
    device_label = "Apple MPS" if device.type == "mps" else "CPU"

    st.sidebar.markdown("### 💻 System Context")
    st.sidebar.info(
        f"**Device**: `{device_label}`  \n"
        f"**Backbone**: `DINOv2-Base`  \n"
        f"**Layers**: `4, 8, 12` (768-d)  \n"
        f"**Classifier**: `Order-3 KAN`  \n"
        f"**Dataset**: `BreaKHis_v1`"
    )

    # Medical Research Disclaimer
    st.sidebar.markdown(
        """
        <div class="disclaimer-box">
            <b>⚠️ Research Prototype</b><br/>
            This dashboard is an AI research prototype for histopathology analysis and is <b>not</b> for clinical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    return page


# ==============================================================================
# 4. PAGE IMPLEMENTATIONS
# ==============================================================================


# ------------------------------------------------------------------------------
# PAGE 1: Dashboard
# ------------------------------------------------------------------------------
def render_dashboard(model_ready, model_err):
    st.title("Adaptive Multi-Scale DINOv2 Feature Fusion with Attention-Guided KAN")
    st.caption("Explainable Breast Cancer Histopathology Classification Framework")

    st.markdown("---")

    # Hero Intro
    st.markdown(
        """
        An AI research platform combining **DINOv2 self-supervised foundation representations** 
        with **adaptive multi-scale channel fusion** and **Kolmogorov-Arnold Networks (KAN)** 
        for explainable binary breast cancer classification (Benign vs. Malignant).
        """
    )

    if not model_ready:
        st.warning(f"⚠️ Model Checkpoint Warning: {model_err}")

    # Core Research Component Cards
    st.markdown("### 🧩 Core Framework Modules")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <h4>🦖 DINOv2</h4>
                <p style="font-size:0.8rem; color:#94a3b8;">
                    Self-supervised ViT backbone (86.5M params) extracting multi-scale visual features.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <h4>🔀 Multi-Scale Fusion</h4>
                <p style="font-size:0.8rem; color:#94a3b8;">
                    Dynamic SE gating combining Layers 4, 8, & 12 with Softmax weight normalization.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <h4>🎯 Attention Gate</h4>
                <p style="font-size:0.8rem; color:#94a3b8;">
                    Soft feature selection with residual identity highway (X + Attn ⊙ X).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            """
            <div class="metric-card">
                <h4>📐 Order-3 KAN</h4>
                <p style="font-size:0.8rem; color:#94a3b8;">
                    Non-linear edge activations parameterized by Cox-de Boor B-splines.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col5:
        st.markdown(
            """
            <div class="metric-card">
                <h4>👁️ Spatial XAI</h4>
                <p style="font-size:0.8rem; color:#94a3b8;">
                    16x16 patch token saliency overlay projecting feature attention onto H&E tissue.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Architecture Pipeline Flow Card
    st.markdown("### 🔄 End-to-End Computational Pipeline")
    flow_col1, flow_col2, flow_col3, flow_col4, flow_col5, flow_col6, flow_col7 = st.columns(7)

    with flow_col1:
        st.markdown('<div class="flow-node">H&E Image</div>', unsafe_allow_html=True)
    with flow_col2:
        st.markdown('<div class="flow-node">DINOv2</div>', unsafe_allow_html=True)
    with flow_col3:
        st.markdown('<div class="flow-node">Layers 4,8,12</div>', unsafe_allow_html=True)
    with flow_col4:
        st.markdown('<div class="flow-node">Adaptive Fusion</div>', unsafe_allow_html=True)
    with flow_col5:
        st.markdown('<div class="flow-node">Attention Gate</div>', unsafe_allow_html=True)
    with flow_col6:
        st.markdown('<div class="flow-node">KAN Classifier</div>', unsafe_allow_html=True)
    with flow_col7:
        st.markdown('<div class="flow-node">Saliency XAI</div>', unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Action Call
    if st.button("🚀 Start Image Analysis", type="primary", use_container_width=True):
        st.session_state["nav_page"] = "🔬 Image Analysis"
        st.rerun()


# ------------------------------------------------------------------------------
# PAGE 2: Image Analysis (Main Interactive Inference Page)
# ------------------------------------------------------------------------------
def render_image_analysis(model, device):
    st.title("🔬 Histopathology Image Analysis")
    st.caption("Upload a breast tissue H&E biopsy image for AI classification and explainability")

    st.markdown("---")

    if model is None:
        st.error("⚠️ Model checkpoint is unavailable. Please verify 'checkpoints/best_model.pth'.")
        return

    # Image Uploader
    uploaded_file = st.file_uploader(
        "Upload Histopathology Image (.png, .jpg, .jpeg)",
        type=["png", "jpg", "jpeg"],
        help="Upload a histopathology slide tile (e.g. BreaKHis 40X, 100X, 200X, or 400X slide tile)",
    )

    if uploaded_file is not None:
        col_img, col_action = st.columns([1, 1])

        try:
            pil_img = Image.open(uploaded_file).convert("RGB")
        except Exception as e:
            st.error(f"Failed to load image file: {e}")
            return

        with col_img:
            st.markdown("#### Input Image Preview")
            st.image(pil_img, use_container_width=True, caption=f"Filename: {uploaded_file.name}")

        with col_action:
            st.markdown("#### Actions")
            st.info("Image loaded successfully. Click below to execute full pipeline inference.")

            analyze_clicked = st.button("⚡ Run Adaptive-DINOv2-KAN Analysis", type="primary", use_container_width=True)

        if analyze_clicked:
            with st.spinner("Executing DINOv2 extraction, multi-scale fusion, and KAN classification..."):
                results = run_pipeline_inference(pil_img, model, device)
                st.session_state["analysis_results"] = results
                st.session_state["analyzed_filename"] = uploaded_file.name

    # Display Prediction Results if Session State exists
    if "analysis_results" in st.session_state:
        res = st.session_state["analysis_results"]
        st.markdown("---")
        st.markdown("## 📊 Research Prediction Results")

        # Prediction Banner
        pred_class = res["predicted_class"]
        conf = res["confidence"]

        if pred_class == "Benign":
            banner_html = f"""
            <div class="banner-benign">
                <span class="badge-benign">BENIGN</span>
                <h2 style="margin: 0.5rem 0 0 0; color: #10b981;">Confidence: {conf:.2f}%</h2>
                <p style="margin: 0; color: #94a3b8; font-size: 0.9rem;">Research Prediction: Low suspicion of malignancy</p>
            </div>
            """
        else:
            banner_html = f"""
            <div class="banner-malignant">
                <span class="badge-malignant">MALIGNANT</span>
                <h2 style="margin: 0.5rem 0 0 0; color: #ef4444;">Confidence: {conf:.2f}%</h2>
                <p style="margin: 0; color: #94a3b8; font-size: 0.9rem;">Research Prediction: Suspicious for malignant lesion</p>
            </div>
            """
        st.markdown(banner_html, unsafe_allow_html=True)
        st.markdown("<br/>", unsafe_allow_html=True)

        # Class Probability Distribution
        col_prob1, col_prob2 = st.columns(2)

        with col_prob1:
            st.markdown("#### Probability Distribution")
            st.write(f"**Benign**: {res['prob_benign']:.2f}%")
            st.progress(res["prob_benign"] / 100.0)

            st.write(f"**Malignant**: {res['prob_malignant']:.2f}%")
            st.progress(res["prob_malignant"] / 100.0)

        with col_prob2:
            st.markdown("#### Export Clinical Reports")
            analyzed_name = st.session_state.get("analyzed_filename", "uploaded_image.png")
            
            # 1. Download Clinical Diagnostic PDF Report
            try:
                pdf_bytes = generate_clinical_pdf_report(
                    filename=analyzed_name,
                    predicted_class=res["predicted_class"],
                    confidence=res["confidence"],
                    prob_benign=res["prob_benign"],
                    prob_malignant=res["prob_malignant"],
                    rgb_img=res["rgb_img"],
                    heatmap_overlay=res["heatmap_overlay"],
                    top_indices=res.get("top_indices", list(range(15))),
                    top_values=res.get("top_values", [0.1]*15),
                )
                st.download_button(
                    label="📄 Download Clinical Diagnostic Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"Clinical_Report_{Path(analyzed_name).stem}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.error(f"Error preparing PDF report: {e}")

            # 2. Download JSON Raw Analysis Report
            top_idx_list = [int(i) for i in res.get("top_indices", [])[:15]] if hasattr(res.get("top_indices", []), "__iter__") else []
            top_val_list = [float(v) for v in res.get("top_values", [])[:15]] if hasattr(res.get("top_values", []), "__iter__") else []

            report_payload = {
                "filename": analyzed_name,
                "prediction": str(res["predicted_class"]),
                "confidence_percent": float(res["confidence"]),
                "probabilities": {
                    "Benign": float(res["prob_benign"]),
                    "Malignant": float(res["prob_malignant"]),
                },
                "top_15_channels": {
                    "indices": top_idx_list,
                    "weights": top_val_list,
                },
                "disclaimer": "AI Research Prototype output. Not for clinical diagnosis.",
            }

            st.download_button(
                label="📥 Download Raw JSON Data",
                data=json.dumps(report_payload, indent=2),
                file_name=f"Analysis_Data_{Path(analyzed_name).stem}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.markdown("---")

        # Inline XAI Preview
        st.markdown("### 👁️ Spatial Feature Saliency Preview")
        xai_col1, xai_col2, xai_col3 = st.columns(3)

        with xai_col1:
            st.image(res["rgb_img"], caption="Normalized Input Tile", use_container_width=True)
        with xai_col2:
            st.image(res["heatmap_overlay"], caption="Spatial Saliency Overlay", use_container_width=True)
        with xai_col3:
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(res["saliency_map"], cmap="jet")
            ax.axis("off")
            ax.set_title("16x16 Patch Token Heatmap")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            st.pyplot(fig)
            plt.close(fig)


# ------------------------------------------------------------------------------
# PAGE 3: Explainability (XAI)
# ------------------------------------------------------------------------------
def render_explainability():
    st.title("💡 Explainable AI & Saliency Visualization")
    st.caption("Inspect spatial feature heatmaps and top-attended channel dimensions")

    st.markdown("---")

    if "analysis_results" not in st.session_state:
        st.info("ℹ️ No active image analysis found. Please run analysis on an uploaded image first.")

        # Show pre-generated quadrant examples if available
        st.markdown("### 🖼️ Pre-generated Quadrant XAI Examples")
        report_json = OUTPUT_DIR / "explainability" / "explainability_report.json"
        if report_json.is_file():
            with open(report_json, "r") as f:
                data = json.load(f)

            tabs = st.tabs(["True Negative (TN)", "True Positive (TP)", "False Positive (FP)", "False Negative (FN)"])
            quad_keys = ["TN", "TP", "FP", "FN"]

            for tab, q_key in zip(tabs, quad_keys):
                with tab:
                    if q_key in data:
                        info = data[q_key]
                        st.markdown(
                            f"**True Label**: `{info['true_label']}` | **Predicted**: `{info['predicted_label']}` | **Confidence**: `{info['confidence']*100:.2f}%`"
                        )
                        img_file = Path(info["save_path"])
                        if img_file.is_file():
                            st.image(str(img_file), use_container_width=True)
        return

    res = st.session_state["analysis_results"]

    st.markdown("### 📊 Active Image XAI Analysis")
    st.markdown(
        f"Analyzing prediction: <span class='badge-benign'>{res['predicted_class']}</span> ({res['confidence']:.2f}% confidence)",
        unsafe_allow_html=True,
    )
    st.markdown("<br/>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1. Spatial Saliency Overlay")
        st.image(res["heatmap_overlay"], use_container_width=True, caption="Jet Heatmap Overlaid on Input Tile")

    with col2:
        st.markdown("#### 2. Top-15 Channel Attention Weights")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(range(15), res["top_values"][::-1], color="teal")
        ax.set_yticks(range(15))
        ax.set_yticklabels([f"Ch {idx}" for idx in res["top_indices"][::-1]])
        ax.set_xlabel("Attention Weight")
        ax.set_title("Top-15 Attended Feature Channels")
        ax.grid(True, linestyle=":", alpha=0.5)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")
    st.markdown("### 🔬 Scientific Interpretability Note")
    st.warning(
        """
        **Methodological Clarification**:
        - **Channel Attention**: Indicates feature dimension importance prior to KAN activation.
        - **Spatial Saliency**: Projects weighted channel attention onto DINOv2 Layer 12 spatial patch tokens ($16 \times 16$ grid).
        - **Limitation**: Attention maps represent representation weighting, not causal clinical necessity.
        """
    )


# ------------------------------------------------------------------------------
# PAGE 4: Model Architecture
# ------------------------------------------------------------------------------
def render_model_architecture():
    st.title("🏛️ Model Architecture Specifications")
    st.caption("Technical breakdown of Adaptive-DINOv2-KAN components")

    st.markdown("---")

    st.markdown("### 1. DINOv2 Feature Extractor Backbone")
    st.markdown(
        """
        - **Model Family**: `facebook/dinov2-base` (Vision Transformer ViT-Base/14, 86.5M parameters).
        - **Pre-training**: Self-supervised pre-training on 142M curated images without supervision.
        - **Selected Multi-Scale Layers**:
          - **Layer 4**: Captures low-level micro-texture, nuclear boundaries, and stain gradients.
          - **Layer 8**: Captures mid-level tissue histology, glandular architecture, and nuclear pleomorphism.
          - **Layer 12**: Captures high-level semantic context and global tumor morphology.
        - **Output Dimensions**: 3 layer features $\in \mathbb{R}^{B \times 768}$.
        """
    )

    st.markdown("---")

    st.markdown("### 2. Adaptive Channel-Wise Feature Fusion")
    st.markdown(
        """
        - **Squeeze-and-Excitation (SE)**: Bottleneck channel refinement ($768 \to 192 \to 768$) per layer.
        - **Joint Gating Network**: Projects concatenated features ($[F_4', F_8', F_{12}'] \in \mathbb{R}^{B \times 2304}$) to gating logits $\mathbf{G} \in \mathbb{R}^{B \times 3 \times 768}$.
        - **Softmax Normalization**:
          $$\\alpha_c, \\beta_c, \\gamma_c = \\text{Softmax}(\\mathbf{G}_{:, :, c}, \\text{dim}=1)$$
          $$\\text{Fused Feature } F_{\\text{fused}} = \\alpha \\odot F_4 + \\beta \\odot F_8 + \\gamma \\odot F_{12} \\quad \\in \\mathbb{R}^{B \\times 768}$$
          Ensures $\\alpha_c + \\beta_c + \\gamma_c = 1.0$ dynamically per channel $c$.
        """
    )

    st.markdown("---")

    st.markdown("### 3. Attention-Guided Kolmogorov-Arnold Network (KAN)")
    st.markdown(
        """
        - **Attention Gate**: Computes soft feature weights $\\mathbf{a} \\in [0, 1]^{B \\times 768}$ with residual identity connection ($X_{\\text{refined}} = X + \\mathbf{a} \\odot X$).
        - **Order-3 B-Spline KAN Layers**:
          - **KAN Layer 1**: Maps $768 \\to 256$ dimensions.
          - **KAN Layer 2**: Maps $256 \\to 2$ classification logits.
          - **Basis Expansion**: Cox-de Boor cubic B-spline recursion ($d=3, N_{\\text{basis}}=18$) with LayerNorm domain stabilization:
            $$\\phi_{o,j}(x) = w_{\\text{base},o,j} \\cdot \\text{SiLU}(\\text{LayerNorm}(x_j)) + \\sum_{k=1}^{18} c_{j,k,o} B_k(\\text{LayerNorm}(x_j))$$
        """
    )


# ------------------------------------------------------------------------------
# PAGE 5: Evaluation Metrics
# ------------------------------------------------------------------------------
def render_evaluation_metrics():
    st.title("📈 Model Evaluation Dashboard")
    st.caption("Quantitative performance metrics evaluated on official BreaKHis test split (2,904 images)")

    st.markdown("---")

    eval_json = OUTPUT_DIR / "evaluation_metrics.json"

    if eval_json.is_file():
        with open(eval_json, "r") as f:
            metrics = json.load(f)

        acc = metrics.get("accuracy", 0.0)
        sens = metrics.get("sensitivity", metrics.get("recall", 0.0))
        prec = metrics.get("precision", 0.0)
        spec = metrics.get("specificity", 0.0)
        f1 = metrics.get("f1_score", metrics.get("f1", 0.0))
        bal_acc = metrics.get("balanced_accuracy", 0.0)
        auc = metrics.get("roc_auc", 0.0)

        # Safely extract total_samples or derive from confusion matrix
        total_samples = metrics.get("total_samples")
        if total_samples is None:
            cm = metrics.get("confusion_matrix", [])
            if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2:
                total_samples = int(cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1])
            else:
                total_samples = "N/A"

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Accuracy", f"{acc * 100:.2f}%")
            st.metric("Sensitivity (Recall)", f"{sens * 100:.2f}%")
        with col2:
            st.metric("Precision", f"{prec * 100:.2f}%")
            st.metric("Specificity", f"{spec * 100:.2f}%")
        with col3:
            st.metric("F1-Score", f"{f1:.4f}")
            st.metric("Balanced Acc", f"{bal_acc * 100:.2f}%")
        with col4:
            st.metric("ROC-AUC", f"{auc:.4f}")
            st.metric(
                "Total Test Images",
                f"{total_samples:,}" if isinstance(total_samples, int) else f"{total_samples}",
            )

        st.markdown("---")

        col_cm, col_roc = st.columns(2)

        cm_png = OUTPUT_DIR / "confusion_matrix.png"
        roc_png = OUTPUT_DIR / "roc_curve.png"

        with col_cm:
            st.markdown("#### Confusion Matrix")
            if cm_png.is_file():
                st.image(str(cm_png), use_container_width=True)
            else:
                st.info("Confusion matrix plot unavailable.")

        with col_roc:
            st.markdown("#### ROC Curve")
            if roc_png.is_file():
                st.image(str(roc_png), use_container_width=True)
            else:
                st.info("ROC curve plot unavailable.")
    else:
        st.info("ℹ️ Evaluation metrics JSON not found in 'outputs/evaluation_metrics.json'.")


# ------------------------------------------------------------------------------
# PAGE 6: Ablation Study
# ------------------------------------------------------------------------------
def render_ablation_study():
    st.title("🧪 Component Ablation Study")
    st.caption("Evaluating incremental architectural contributions (Experiments A through E)")

    st.markdown("---")

    ablation_json = OUTPUT_DIR / "ablation_results.json"
    ablation_png = OUTPUT_DIR / "ablation_comparison.png"

    if ablation_json.is_file():
        with open(ablation_json, "r") as f:
            abl = json.load(f)

        st.markdown("### 📊 Component Variant Performance Comparison")

        rows = []
        for exp_key, data in abl.items():
            exp_name = data.get("name", exp_key)
            acc = data.get("accuracy", 0.0)
            prec = data.get("precision", 0.0)
            rec = data.get("recall", data.get("sensitivity", 0.0))
            spec = data.get("specificity", 0.0)
            f1 = data.get("f1_score", data.get("f1", 0.0))
            bal_acc = data.get("balanced_accuracy", 0.0)
            auc = data.get("roc_auc", 0.0)

            rows.append(
                {
                    "Experiment Variant": exp_name,
                    "Accuracy": f"{acc * 100:.2f}%",
                    "Precision": f"{prec:.4f}",
                    "Recall": f"{rec:.4f}",
                    "Specificity": f"{spec * 100:.2f}%",
                    "F1-Score": f"{f1:.4f}",
                    "Balanced Acc": f"{bal_acc * 100:.2f}%",
                    "ROC-AUC": f"{auc:.4f}",
                }
            )

        st.dataframe(rows, use_container_width=True)

        if ablation_png.is_file():
            st.markdown("### 📈 Visual Metric Comparison")
            st.image(str(ablation_png), use_container_width=True)

        st.markdown("---")
        st.markdown(
            """
            **Ablation Study Insights**:
            - **Multi-Scale Feature Gain**: Extracting Layers 4, 8, 12 increases accuracy from **34.68%** (Layer 12 alone) to **63.29%** (+28.61% gain).
            - **Adaptive Fusion Gain**: Softmax weight normalization improves specificity from 1.59% (mean fusion) to **9.42%**.
            - **Attention Gate Impact**: Soft channel attention yields the highest **ROC-AUC (0.5631)** and highest **Specificity (66.67%)**.
            """
        )
    else:
        st.info("ℹ️ Ablation results not found in 'outputs/ablation_results.json'.")


# ------------------------------------------------------------------------------
# PAGE 7: Sample Predictions
# ------------------------------------------------------------------------------
def render_sample_predictions():
    st.title("🖼️ Sample Predictions & XAI Visualizations")
    st.caption("Browse pre-computed test set predictions across confusion matrix quadrants")

    st.markdown("---")

    xai_dir = OUTPUT_DIR / "explainability"
    report_json = xai_dir / "explainability_report.json"

    if report_json.is_file():
        with open(report_json, "r") as f:
            report = json.load(f)

        quadrant_selected = st.selectbox(
            "Select Confusion Matrix Quadrant Sample",
            [
                "True Negative (TN - Benign correctly predicted as Benign)",
                "True Positive (TP - Malignant correctly predicted as Malignant)",
                "False Positive (FP - Benign falsely predicted as Malignant)",
                "False Negative (FN - Malignant falsely predicted as Benign)",
            ],
        )

        key_map = {
            "True Negative": "TN",
            "True Positive": "TP",
            "False Positive": "FP",
            "False Negative": "FN",
        }
        quad_key = "TN"
        for k, v in key_map.items():
            if k in quadrant_selected:
                quad_key = v
                break

        if quad_key in report:
            sample_data = report[quad_key]
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("#### Sample Metadata")
                st.write(f"**True Label**: `{sample_data['true_label']}`")
                st.write(f"**Predicted Label**: `{sample_data['predicted_label']}`")
                st.write(f"**Confidence**: `{sample_data['confidence']*100:.2f}%`")
                st.write(f"**Correct Classification**: `{sample_data['correct']}`")

            with col2:
                img_path = Path(sample_data["save_path"])
                if img_path.is_file():
                    st.image(str(img_path), use_container_width=True, caption=f"4-Panel XAI Plot ({quad_key})")
                else:
                    st.warning(f"Image artifact '{img_path.name}' not found.")
    else:
        st.info("ℹ️ Sample explainability report not found in 'outputs/explainability/explainability_report.json'.")


# ------------------------------------------------------------------------------
# PAGE 8: About & Medical Disclaimer
# ------------------------------------------------------------------------------
def render_about():
    st.title("ℹ️ About Adaptive-DINOv2-KAN")
    st.caption("Project background, system architecture details, and academic disclaimers")

    st.markdown("---")

    st.markdown(
        """
        ### Project Background
        **Adaptive-DINOv2-KAN** is an explainable deep learning research framework designed for binary 
        breast cancer histopathology classification. It integrates self-supervised vision transformer representations 
        with dynamic channel-wise multi-scale feature fusion and Kolmogorov-Arnold Networks (KAN).

        ### Citation & References
        1. **DINOv2 Foundation Model**: Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
        2. **Kolmogorov-Arnold Networks**: Liu, Z., et al. (2024). *KAN: Kolmogorov-Arnold Networks*. arXiv:2404.19756.
        3. **BreaKHis Dataset**: Spanhol, F. A., et al. (2016). *A Dataset for Breast Cancer Histopathology Image Classification*. IEEE Transactions on Biomedical Engineering, 63(7), 1455-1462.
        """
    )

    st.markdown("---")
    st.warning(
        """
        ### ⚠️ Medical Research Disclaimer
        This web application is a research prototype intended solely for algorithmic benchmarking and scientific evaluation. 
        It is **not** a clinically deployed medical diagnostic system and must **not** be used for patient diagnosis or treatment planning.
        """
    )


# ==============================================================================
# 5. MAIN APPLICATION ENTRY POINT
# ==============================================================================
def main():
    selected_page = render_sidebar()

    # Handle button navigation overrides
    if "nav_page" in st.session_state:
        selected_page = st.session_state["nav_page"]
        del st.session_state["nav_page"]

    # Load Model Once
    model, model_err = load_trained_model(CHECKPOINT_PATH)
    device = get_device()

    # Route Navigation
    if selected_page == "📊 Dashboard":
        render_dashboard(model is not None, model_err)
    elif selected_page == "🔬 Image Analysis":
        render_image_analysis(model, device)
    elif selected_page == "💡 Explainability (XAI)":
        render_explainability()
    elif selected_page == "🏛️ Model Architecture":
        render_model_architecture()
    elif selected_page == "📈 Evaluation Metrics":
        render_evaluation_metrics()
    elif selected_page == "🧪 Ablation Study":
        render_ablation_study()
    elif selected_page == "🖼️ Sample Predictions":
        render_sample_predictions()
    elif selected_page == "ℹ️ About":
        render_about()


if __name__ == "__main__":
    main()
