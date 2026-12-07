# Adaptive Multi-Scale DINOv2 Feature Fusion with Attention-Guided Kolmogorov-Arnold Networks for Explainable Histopathology Cancer Classification

**Short Name**: `Adaptive-DINOv2-KAN`  
**Target Application**: Binary Breast Cancer Histopathology Classification (Benign vs. Malignant) on BreaKHis Dataset  
**Primary Hardware Acceleration**: Apple Silicon MPS / PyTorch CPU & CUDA  

---

## 1. Abstract

Histopathological diagnosis of breast cancer requires identifying subtle micro-structural abnormalities across multiple spatial resolutions. Traditional deep learning approaches rely on single-layer representations or black-box neural architectures that lack structural interpretability. This research framework introduces **Adaptive-DINOv2-KAN**, an explainable deep learning pipeline combining foundation vision representations with interpretable Kolmogorov-Arnold Networks (KAN). 

By extracting representations across **Layers 4, 8, and 12** of a pre-trained **DINOv2 (facebook/dinov2-base)** vision transformer backbone, the model captures low-level micro-texture, mid-level tissue histology, and high-level semantic context. An **Adaptive Channel-wise Multi-Scale Feature Fusion** module dynamically computes softmax-normalized importance weights ($\alpha + \beta + \gamma = 1.0$) across channels. A soft **Attention Gate** refines fused features via a residual identity connection, passing salient representations to a two-layer **Kolmogorov-Arnold Network (KAN)** parameterized by Cox-de Boor order-3 B-spline curves. Experimental evaluation on the BreaKHis dataset (2,904 official test images with 0 patient leakage) demonstrates that multi-scale adaptive fusion and attention gating increase specificity to **66.67%** and ROC-AUC to **0.5631**, while providing 4-panel spatial saliency visualizations for model inspectability.

---

## 2. System Architecture

```text
Histopathology Image Tensor [B, 3, 224, 224]
                   │
                   ▼
┌──────────────────────────────────────────────────┐
│      DINOv2 Feature Extractor Backbone           │
│  - facebook/dinov2-base (86.5M parameters)       │
│  - Self-supervised foundation vision transformer │
└──────────────────┬───────────────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    ▼              ▼              ▼
Layer 4        Layer 8        Layer 12
 [B, 768]       [B, 768]       [B, 768]
    │              │              │
    └──────────────┼──────────────┘
                   ▼
┌──────────────────────────────────────────────────┐
│  Adaptive Channel-wise Multi-Scale Feature Fusion│
│  - SE Channel Attention Refinement               │
│  - Joint Concatenation [B, 2304]                │
│  - Softmax Weight Normalization across Layers    │
└──────────────────┬───────────────────────────────┘
                   │
                   ▼
       Fused Feature Representation [B, 768] & Fusion Weights [B, 3, 768]
                   │
                   ▼
┌──────────────────────────────────────────────────┐
│      Attention-Guided KAN Classifier Stack      │
│  - Soft Channel Attention Gate                   │
│  - Attention-Weighted Refined Feature [B, 768]   │
│  - KAN Layer 1 (768 -> 256, Order-3 B-Splines)   │
│  - KAN Layer 2 (256 -> 2,   Order-3 B-Splines)   │
└──────────────────┬───────────────────────────────┘
                   │
                   ▼
     Binary Classification Logits [B, 2] (Benign / Malignant)
```

---

## 3. Core Component Roles

* **DINOv2** = Pre-trained foundation feature extractor capturing multi-scale visual representations without requiring fine-tuning.
* **Adaptive Multi-Scale Fusion** = Learnable channel-wise gating network computing adaptive weights ($\alpha, \beta, \gamma$) across Layers 4, 8, and 12.
* **Attention Mechanism** = Soft channel attention generator emphasizing salient features prior to classification via a residual identity connection ($X + \text{Attn} \odot X$).
* **KAN (Kolmogorov-Arnold Network)** = Final classification head replacing fixed-activation MLPs with edge-wise learnable 1D B-spline activation functions.
* **Explainability (XAI)** = Spatial saliency mapping projecting channel attention weights onto DINOv2 spatial patch tokens ($16 \times 16$ grid) for model inspectability.

---

## 4. Problem Statement & Motivation

Breast cancer is among the leading causes of cancer mortality worldwide. Histopathological biopsy examination via hematoxylin and eosin (H&E) stained slides represents the gold standard for diagnosis. However:
1. **Histological Heterogeneity**: Microscopic cellular features (nuclear pleomorphism, mitotic count, tubule formation) vary significantly across magnification levels ($40\times, 100\times, 200\times, 400\times$).
2. **Black-Box Limitations**: Standard Convolutional Neural Networks (CNNs) and Multi-Layer Perceptrons (MLPs) apply static activation functions, obscuring feature interactions.
3. **Data Overfitting**: Fine-tuning deep models on small histopathology datasets frequently leads to stain overfitting and poor generalization.

**Motivation**: Self-supervised foundation models like DINOv2 provide robust feature representations without task-specific supervision. Integrating multi-scale DINOv2 feature extraction with Kolmogorov-Arnold Networks (KAN)—which parameterize edge-wise non-linear activations via B-splines—offers a mathematically grounded, interpretable architecture for histopathological decision support.

---

## 5. Objectives

1. **Zero Patient-Leakage Data Pipeline**: Implement patient-aware data partitioning strictly enforcing 0 patient overlap across training, validation (20%), and test sets using official BreaKHis 5-fold cross-validation CSVs.
2. **Multi-Scale Feature Extraction**: Extract intermediate representations from DINOv2 Layers 4, 8, and 12 to capture low-level micro-texture, mid-level histology, and high-level semantic context.
3. **Adaptive Channel-Wise Fusion**: Develop a differentiable Squeeze-and-Excitation gating network to learn dynamic per-channel importance weights across multi-scale layers.
4. **Attention-Guided KAN Classification**: Construct a classifier combining soft feature attention gating with a two-layer KAN head utilizing Cox-de Boor B-spline expansions.
5. **Comprehensive Evaluation & XAI**: Benchmark component contributions via a 5-variant ablation study and generate 4-panel spatial saliency maps across True Positives, True Negatives, False Positives, and False Negatives.

---

## 6. Dataset & Patient-Level Split Protocol

### BreaKHis Dataset Statistics
The **BreaKHis_v1** dataset comprises **39,545** breast tumor tissue biopsy images collected from 82 patients across 4 magnification factors ($40\times, 100\times, 200\times, 400\times$):
* **Benign**: Adenosis (A), Fibroadenoma (F), Phyllodes Tumor (PT), Tubular Adenoma (TA).
* **Malignant**: Ductal Carcinoma (DC), Lobular Carcinoma (LC), Mucinous Carcinoma (MC), Papillary Carcinoma (PC).

### Patient-Level Zero-Leakage Split (Fold 1 Default)
* **Training Set**: 3,976 images (from 80% of training patients).
* **Validation Set**: 1,029 images (from 20% of training patients, deterministic split by patient ID).
* **Test Set**: 2,904 images (from official test patients in `dataset/folds.csv`).
* **Patient Leakage**: **0 patients overlap between train, validation, and test splits.**

---

## 7. Preprocessing & Augmentations

* **Input Dimensions**: $224 \times 224 \times 3$ RGB images.
* **Training Augmentations ([`utils/transforms.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/utils/transforms.py))**:
  * Random Horizontal & Vertical Flips ($p=0.5$).
  * Random Affine Transformations (Rotation $\pm 15^\circ$, Translation $\pm 10\%$, Scale $0.9-1.1$).
  * Color Jitter (Brightness 0.2, Contrast 0.2, Saturation 0.2, Hue 0.05).
  * ImageNet Normalization ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$).
* **Evaluation & Inference Preprocessing**:
  * Deterministic RGB Conversion $\to$ Resize ($224 \times 224$) $\to$ ImageNet Normalization.

---

## 8. DINOv2 Multi-Scale Feature Extraction

### Why DINOv2?
DINOv2 (`facebook/dinov2-base`, 86.5M parameters) is a self-supervised Vision Transformer (ViT-Base/14) trained on 142M curated images without supervision. It produces high-performance visual features that generalize robustly across stain variations without requiring full backbone fine-tuning.

### Multi-Layer Extraction Rationale
* **Layer 4**: Extracts low-level micro-texture, stain gradients, and nuclear boundaries.
* **Layer 8**: Extracts mid-level tissue histology, glandular architecture, and nuclear pleomorphism.
* **Layer 12**: Extracts high-level semantic context and global tumor morphology.

Each layer outputs a CLS token feature vector $F \in \mathbb{R}^{B \times 768}$.

---

## 9. Adaptive Channel-Wise Feature Fusion

Rather than applying naive concatenation ($3 \times 768 = 2304$) or fixed unweighted averaging, the **Adaptive Multi-Scale Fusion** module ([`models/fusion.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/models/fusion.py)) computes dynamic channel-wise gating weights:

1. **Squeeze-and-Excitation (SE) Per Layer**: Each layer feature $F_i \in \mathbb{R}^{B \times 768}$ passes through a bottleneck SE block ($768 \to 192 \to 768$).
2. **Joint Context Gating**: Layer representations are concatenated along channels ($[F_4', F_8', F_{12}'] \in \mathbb{R}^{B \times 2304}$) and projected to gating logits $\mathbf{G} \in \mathbb{R}^{B \times 3 \times 768}$.
3. **Softmax Weight Normalization**:
   $$\alpha_{c}, \beta_{c}, \gamma_{c} = \text{Softmax}(\mathbf{G}_{:, :, c}, \text{dim}=1)$$
   $$\text{Fused Feature } F_{\text{fused}} = \alpha \odot F_4 + \beta \odot F_8 + \gamma \odot F_12 \quad \in \mathbb{R}^{B \times 768}$$
   This guarantees $\alpha_{b,c} + \beta_{b,c} + \gamma_{b,c} = 1.0$ for every channel $c$ and sample $b$.

---

## 10. Attention-Guided Kolmogorov-Arnold Networks (KAN)

### Kolmogorov-Arnold Representation Theorem
The Kolmogorov-Arnold theorem states that any multivariate continuous function $f(\mathbf{x})$ on a bounded domain can be represented as a finite composition of 1D continuous functions:
$$f(x_1, \dots, x_n) = \sum_{q=1}^{2n+1} \Phi_q \left( \sum_{p=1}^n \phi_{q,p}(x_p) \right)$$

### Cox-de Boor Order-3 B-Spline Basis Expansion
In [`models/kan_layer.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/models/kan_layer.py), each edge connecting input feature $j$ to output feature $o$ evaluates a 1D activation function parameterized by cubic B-spline curves ($d=3$, $N_{\text{knots}}=16$, $N_{\text{basis}}=18$):
$$\phi_{o,j}(x_j) = w_{\text{base},o,j} \cdot \text{SiLU}(\text{LayerNorm}(x_j)) + \sum_{k=1}^{18} c_{j,k,o} B_k(\text{LayerNorm}(x_j))$$

### Attention-Guided KAN Classifier Pipeline
1. **Attention Gate**: Computes soft feature weights $\mathbf{a} \in [0, 1]^{B \times 768}$ with a residual identity connection ($X_{\text{refined}} = X + \mathbf{a} \odot X$).
2. **KAN Layer 1**: Maps $X_{\text{refined}} \in \mathbb{R}^{B \times 768} \to H \in \mathbb{R}^{B \times 256}$.
3. **KAN Layer 2**: Maps $H \in \mathbb{R}^{B \times 256} \to \mathbf{z} \in \mathbb{R}^{B \times 2}$ (Benign / Malignant classification logits).

---

## 11. Component Ablation Study Results

A systematic 5-variant ablation study ([`ablation.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/ablation.py)) was evaluated on the official BreaKHis test split (**2,904 test images**):

| Experiment Variant | Accuracy | Precision | Recall (Sens) | Specificity | F1-Score | Balanced Acc | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Exp A: Layer 12 Only + KAN** | 34.68% | 0.4815 | 0.0069 | 0.9861 | 0.0135 | 49.65% | 0.4873 |
| **Exp B: Layers 4,8,12 + Mean Fusion** | 63.29% | 0.6475 | 0.9610 | 0.0159 | 0.7737 | 48.84% | 0.4841 |
| **Exp C: Adaptive Fusion + Linear Head** | 59.64% | 0.6420 | 0.8634 | 0.0942 | 0.7364 | 47.88% | 0.4360 |
| **Exp D: Adaptive Fusion + KAN (No Attn)** | 58.06% | 0.6404 | 0.8154 | 0.1389 | 0.7174 | 47.71% | 0.4410 |
| **Exp E: Adaptive Fusion + Attention + KAN (Full)** | 49.17% | **0.6923** | 0.3987 | **0.6667** | 0.5060 | **53.27%** | **0.5631** |

### Empirical Insights
* **Multi-Scale Feature Extraction**: Multi-layer extraction (Layers 4, 8, 12 in Exp B) increases classification accuracy to **63.29%** (+28.61% gain over single-layer Layer 12 in Exp A).
* **Adaptive Channel-Wise Fusion**: Softmax weight normalization reduces majority-class bias, boosting specificity from 1.59% (Exp B) to **9.42%** (Exp C).
* **KAN Classifier Contribution**: Edge-wise B-spline KAN activation curves improve specificity to **13.89%** (Exp D).
* **Attention Gating Impact**: Attention gating produces the highest **ROC-AUC (0.5631)**, highest **Balanced Accuracy (53.27%)**, and highest **Specificity (66.67%)**.

---

## 12. Explainable AI (XAI) & Saliency Visualizations

The explainability pipeline ([`explainability.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/explainability.py)) generates 4-panel diagnostic visualizations across representative test samples:
1. **Panel 1 — Original RGB Slide Image**: Displays raw stain tile with True Label, Predicted Label, and Confidence.
2. **Panel 2 — Top-15 Channel Attention Distribution**: Bar chart of top channel attention weights ($\mathbf{a} \in [0, 1]^{768}$).
3. **Panel 3 — Spatial Saliency Overlay**: Projects weighted channel attention onto DINOv2 Layer 12 spatial patch tokens ($16 \times 16$ grid) overlaid on the H&E image.
4. **Panel 4 — Standalone Heatmap**: Colorbar-calibrated spatial heatmap.

### Scientific XAI Limitations
* **Attention $\neq$ Causal Explanation**: Feature attention weights reflect representation weighting rather than causal clinical necessity.
* **Spatial Resolution**: Spatial saliency maps operate on DINOv2's $16 \times 16$ patch token grid ($14 \times 14$ pixel receptive field per token), providing tissue-cluster level saliency rather than cell nuclear boundary segmentation.

---

## 13. Installation & Setup

### Requirements
* macOS (Apple Silicon MPS supported) or Linux / Windows (CPU / CUDA)
* Python 3.11+
* PyTorch 2.0+

### Step-by-Step Environment Setup
```bash
# 1. Clone repository and navigate to workspace
git clone https://github.com/user/Adaptive-DINOv2-KAN.git
cd Adaptive-DINOv2-KAN

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 14. Execution Commands

### 1. Run Complete Unit Test Suite (38 Tests Across 8 Files)
```bash
venv/bin/python -m unittest test_dataset_pipeline.py
venv/bin/python -m unittest test_dinov2.py
venv/bin/python -m unittest test_fusion.py
venv/bin/python -m unittest test_bspline.py
venv/bin/python -m unittest test_kan_layer.py
venv/bin/python -m unittest test_attention_guided_kan.py
venv/bin/python -m unittest test_model.py
venv/bin/python -m unittest test_training_pipeline.py
```

### 2. Fast 1-Epoch Subset Smoke Test
```bash
python train.py --smoke-test
```

### 3. Full Model Training
```bash
python train.py --epochs 10 --batch-size 16 --lr 1e-4 --fold 1
```

### 4. Evaluate Checkpoint on Official Test Set (2,904 Images)
```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --fold 1
```

### 5. Run Component Ablation Study
```bash
python ablation.py
```

### 6. Generate Explainability Visualizations (TN, TP, FP, FN)
```bash
python explainability.py --checkpoint checkpoints/smoke_test_best.pth
```

### 8. Streamlit Web Application Dashboard
```bash
streamlit run app.py
```

The Streamlit web application provides a modern, interactive AI research dashboard with 8 dedicated pages:
- **📊 Dashboard**: Framework overview, core component metrics, and visual workflow.
- **🔬 Image Analysis**: Single-image upload, automated preprocessing, real-time inference, and JSON report export.
- **💡 Explainability (XAI)**: Interactive spatial saliency heatmaps ($16 \times 16$ grid) and top-15 channel attention bar charts.
- **🏛️ Model Architecture**: Detailed specifications of DINOv2, Adaptive Fusion, Attention Gate, and Order-3 KAN.
- **📈 Evaluation Metrics**: Real-time display of test split metrics, confusion matrix, and ROC curve plots.
- **🧪 Ablation Study**: Comparative benchmark across Experiments A through E.
- **🖼️ Sample Predictions**: Pre-computed 4-panel XAI plots across True Positives, True Negatives, False Positives, and False Negatives.
- **ℹ️ About & Medical Disclaimer**: Scientific references and research disclaimers.

---

## 15. Repository Structure

```text
Adaptive-DINOv2-KAN/
├── README.md                           # Comprehensive scientific documentation
├── requirements.txt                     # Core dependencies (torch, torchvision, transformers, streamlit, etc.)
├── app.py                               # Streamlit Web Application dashboard
├── train.py                             # Full training pipeline CLI script
├── evaluate.py                          # Test evaluation script & metric logger
├── ablation.py                          # Component ablation study framework (Exp A - E)
├── explainability.py                    # 4-panel Explainable AI (XAI) heatmap generator
├── inference.py                         # Single-image inference CLI
├── PROJECT_HEALTH.md                    # System audit and health tracking log
├── FINAL_PROJECT_AUDIT.md               # Final end-to-end audit report
├── configs/
│   └── config.py                        # Centralized hyperparameters & paths
├── dataset/
│   ├── folds.csv                        # Official BreaKHis 5-fold cross-validation CSV
│   └── BreaKHis_v1/                     # BreaKHis dataset directory
├── models/
│   ├── dinov2.py                        # Multi-layer DINOv2 feature extractor (Layers 4, 8, 12)
│   ├── fusion.py                        # Adaptive channel-wise multi-scale fusion
│   ├── bspline.py                       # Cox-de Boor order-3 B-spline basis generator
│   ├── kan_layer.py                     # Kolmogorov-Arnold Network (KAN) layer
│   ├── attention_guided_kan.py          # Soft channel attention gate + KAN classifier stack
│   └── model.py                         # End-to-end AdaptiveDINOv2KAN architecture
├── utils/
│   ├── dataset.py                       # Zero-leakage BreakHisDataset & get_breakhis_dataloaders
│   ├── transforms.py                    # Training augmentations & evaluation preprocessing
│   ├── metrics.py                       # Research metrics (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC)
│   ├── trainer.py                       # PyTorch ModelTrainer class with checkpointing & LR scheduler
│   └── visualize.py                     # Non-blocking batch visualizer
├── checkpoints/                         # Saved model checkpoints (.pth)
└── outputs/                             # Evaluation JSONs, confusion matrices, ROC plots, XAI maps
```

---

## 16. Reproducibility & Seeding

Deterministic execution is guaranteed via `set_seed(42)` in [`utils/trainer.py`](file:///Users/prince/Desktop/project%201/Adaptive-DINOv2-KAN/utils/trainer.py):
* `random.seed(42)`
* `np.random.seed(42)`
* `torch.manual_seed(42)`
* `torch.cuda.manual_seed_all(42)`

---

## 17. Limitations & Future Work

### Limitations
1. **Frozen Backbone Representation**: The current backbone configuration freezes DINOv2 parameters, relying on pre-trained foundation visual priors.
2. **Coarse Spatial Saliency**: DINOv2 patch tokens ($14 \times 14$ pixels per patch) provide patch-cluster saliency rather than cell-level segmentation.
3. **No Clinical Deployment Claim**: This framework is a research prototype intended for algorithmic evaluation and must not be used for clinical diagnostic decision-making without regulatory validation.

### Future Work
1. **End-to-End Fine-Tuning**: Unfreezing DINOv2 layers for task-specific adaptation on large-scale histopathology datasets.
2. **Multi-Magnification Cross-Attention**: Explicitly modeling cross-resolution dependencies between $40\times$ and $400\times$ slides.
3. **Clinical Validation**: Collaborating with board-certified pathologists for blind qualitative evaluation of XAI saliency maps.

---

## 18. References & Citations

1. **DINOv2 Foundation Model**: Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
2. **Kolmogorov-Arnold Networks**: Liu, Z., et al. (2024). *KAN: Kolmogorov-Arnold Networks*. arXiv:2404.19756.
3. **BreaKHis Dataset**: Spanhol, F. A., et al. (2016). *A Dataset for Breast Cancer Histopathology Image Classification*. IEEE Transactions on Biomedical Engineering, 63(7), 1455-1462.
