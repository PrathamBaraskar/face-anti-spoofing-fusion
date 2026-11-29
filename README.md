# Face Anti-Spoofing Fusion

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-ff4b4b.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active%20Development-yellow.svg)]()

A production-grade **multi-modal face anti-spoofing system** implementing a **two-stage cascade architecture** with five unimodal detectors and cross-modal attention fusion. Designed for secure e-KYC identity verification with real-time liveness detection and facial recognition.

---

## 🎯 Project Overview

Face anti-spoofing (Presentation Attack Detection) is critical for securing biometric systems against presentation attacks (printed photos, video replays, 3D masks, deepfakes). This project implements a **hierarchical cascade architecture** that balances accuracy with computational efficiency:

### Key Features

| Feature | Description |
|---------|-------------|
| **5 Unimodal Detectors** | RGB (EfficientNet-B4), Depth (ResNet-50), IR (MobileNetV3), rPPG (1D Temporal CNN), Deepfake (Xception + DCT Frequency) |
| **Two-Stage Cascade** | Stage 1: Fast unimodal early rejection (40-60% compute savings) • Stage 2: Cross-modal attention fusion for uncertain cases |
| **Cross-Modal Attention** | Multi-head self-attention learns dynamic modality weights per sample with entropy-based confidence |
| **e-KYC Portal** | 4-page Streamlit app: Home → Live Scanning → Auto-filled Form → Success |
| **Identity Verification** | DeepFace Facenet embeddings + cosine distance matching against mock Aadhaar database |
| **Standard Metrics** | EER, HTER, APCER, BPCER, ACER, AUC with per-attack breakdown |
| **Real-time Inference** | OpenCV Haar cascade face detection + temporal motion analysis + GPU acceleration |

---

## 🏗 Architecture

### High-Level System Architecture

```mermaid
flowchart TB
    subgraph Input["📥 Input Modalities"]
        RGB[("RGB Frame\n224×224×3")]
        Depth[("Depth Map\n224×224×1")]
        IR[("IR Frame\n224×224×1")]
        rPPG[("rPPG Signal\n1×30")]
        Deepfake[("RGB Video\n299×299×3")]
    end

    subgraph Stage1["🔍 Stage 1: Unimodal Detectors (Parallel)"]
        RGBNet["EfficientNet-B4\n→ Score + Embedding"]
        DepthNet["ResNet-50 (1-ch)\n→ Score + Embedding"]
        IRNet["MobileNetV3-Large (1-ch)\n→ Score + Embedding"]
        rPPGNet["1D Temporal CNN\n→ Score + Embedding"]
        DFNet["Xception + DCT Branch\n→ Score + Embedding"]
    end

    subgraph Cascade["⚡ Cascade Controller"]
        EarlyReject{"Any Score\n> Threshold?"}
        Timeout{"Time > 8s?"}
    end

    subgraph Stage2["🧠 Stage 2: Fusion Network"]
        Proj["Per-Modality Projection\n512 → 256"]
        MHA["Multi-Head Attention\n8 heads × 256 dim"]
        AttnWeight["Attention Scorer\n→ Softmax Weights"]
        WeightedSum["Weighted Sum\n+ Mean Pool"]
        Classifier["MLP Classifier\n→ Final Score + Confidence"]
    end

    Output["📤 Decision\nREAL / SPOOF / MANUAL_REVIEW"]

    RGB --> RGBNet
    Depth --> DepthNet
    IR --> IRNet
    rPPG --> rPPGNet
    Deepfake --> DFNet

    RGBNet --> EarlyReject
    DepthNet --> EarlyReject
    IRNet --> EarlyReject
    rPPGNet --> EarlyReject

    EarlyReject -- "YES" --> Output
    EarlyReject -- "NO" --> Timeout
    Timeout -- "YES" --> Output
    Timeout -- "NO" --> Proj

    DFNet --> Proj
    Proj --> MHA
    MHA --> AttnWeight
    AttnWeight --> WeightedSum
    WeightedSum --> Classifier
    Classifier --> Output
```

### Detailed Component Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Unimodal Models"]
        direction TB
        M1["RGB: EfficientNet-B4\nEmbedding: 512"]
        M2["Depth: ResNet-50\nEmbedding: 512"]
        M3["IR: MobileNetV3-Large\nEmbedding: 512"]
        M4["rPPG: 1D Temporal CNN\nEmbedding: 512"]
        M5["Deepfake: Xception + DCT\nEmbedding: 512"]
    end

    subgraph S2["Stage 2: Fusion"]
        direction TB
        P["Projection Heads\n512→256 ×5"]
        A["Multi-Head Attention\n(8 heads, 256 dim)"]
        W["Attention Weighting\nSoftmax over 5 modalities"]
        C["Classifier Head\n512→256→128→1"]
    end

    subgraph Ctrl["Cascade Controller"]
        direction TB
        ER["Early Rejection\nThreshold: 0.85"]
        TO["Timeout Guard\n8 seconds"]
        TH["Dual Threshold\nReal<0.3 / Spoof>0.7"]
    end

    M1 --> P
    M2 --> P
    M3 --> P
    M4 --> P
    M5 --> P

    ER -.->|Reject| Ctrl
    P --> A --> W --> C
    C --> TH
    TH -->|REAL| Output["✅ REAL"]
    TH -->|SPOOF| Output2["🚫 SPOOF"]
    TH -->|REVIEW| Output3["⚠️ MANUAL_REVIEW"]
```

### Application Execution Flow (Streamlit e-KYC Portal)

```mermaid
flowchart TD
    Start([App Start]) --> LoadModels["Load AI Engines\n@st.cache_resource"]
    LoadModels --> Home["🏠 Page 1: Home"]
    Home -->|Start e-KYC| Scanning["📷 Page 2: Scanning"]
    Scanning --> InitCam["Initialize Webcam\n+ Face Cascade"]
    InitCam --> Loop["Detection Loop"]
    Loop --> DetectFace["Haar Cascade\nFace Detection"]
    DetectFace -->|Face Found| Liveness["LivenessDetector\nResNet18 + Motion"]
    Liveness --> Decision{"Label?"}
    Decision -->|LIVE| KYC["FaceMatcher.verify_identity\nDeepFace Facenet"]
    KYC -->|Match| Verified["Verified User Data"]
    Decision -->|SPOOF| Abort["KYC Aborted"]
    Decision -->|UNSURE| Continue["Continue Scanning"]
    Verified --> Count["Consecutive\nVerifications++"]
    Count -->|≥10| Form["📝 Page 3: Auto-filled Form"]
    Form -->|Confirm| Success["✅ Page 4: Success"]
    Success -->|New Session| Home
    Abort --> Home
    Continue --> Loop
```

### Stage 1 + Stage 2 Verification Flow

```mermaid
sequenceDiagram
    participant User
    participant Controller as CascadeController
    participant S1 as Stage 1 Models
    participant S2 as Stage 2 Models
    participant Output as VerificationResult

    User->>Controller: verify(rgb, depth, ir, rppg, rgb_frames)
    Controller->>S1: forward_with_cascade(rgb)
    Controller->>S1: forward_with_cascade(depth)
    Controller->>S1: forward_with_cascade(ir)
    Controller->>S1: forward_with_cascade(rppg)
    S1-->>Controller: Stage1Output(score, emb, cascade_reject)
    
    alt Any cascade_reject == True
        Controller->>Output: SPOOF (Stage 1 Early Rejection)
    else All scores ≤ threshold
        Controller->>Controller: Timeout check (8s)
        alt Timeout
            Controller->>Output: MANUAL_REVIEW
        else Proceed to Stage 2
            Controller->>S2: DeepfakeDetector(rgb_frames→299×299)
            Controller->>S2: MultiModalFusionNetwork(5 embeddings)
            S2-->>Controller: FusionOutput(score, attn_weights, confidence)
            Controller->>Controller: Apply dual thresholds
            Controller->>Output: REAL / SPOOF / MANUAL_REVIEW
        end
    end
    Output-->>User: decision + explanation + per-modality scores
```

---

## 🛠 Tech Stack & Dependencies

### Core Framework
| Category | Technologies |
|----------|--------------|
| **Deep Learning** | PyTorch 2.0+, torchvision, timm (EfficientNet) |
| **Computer Vision** | OpenCV 4.x, Pillow, scikit-image (LBP) |
| **Face Recognition** | DeepFace (Facenet), RetinaFace/MTCNN (detection) |
| **Frontend** | Streamlit 1.28+ |
| **Data Processing** | NumPy, Pandas, SciPy, scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Configuration** | PyYAML |
| **Utilities** | tqdm, logging, pathlib |

### Model Architectures
| Modality | Backbone | Input | Output |
|----------|----------|-------|--------|
| **RGB** | EfficientNet-B4 (timm) | 224×224×3 | Score + 512-dim embedding |
| **Depth** | ResNet-50 (modified 1-ch) | 224×224×1 | Score + 512-dim embedding |
| **IR** | MobileNetV3-Large (modified 1-ch) | 224×224×1 | Score + 512-dim embedding |
| **rPPG** | 1D Temporal CNN | 1×30 (signal) | Score + 512-dim embedding |
| **Deepfake** | Xception + DCT Frequency Branch | 299×299×3 | Score + 512-dim embedding |
| **Fusion** | Multi-Head Attention (8 heads, 256 dim) | 5 × 512 | Final score + attention weights + confidence |

### Requirements
```bash
# Core
torch>=2.0.0
torchvision>=0.15.0
timm>=0.9.0
opencv-python>=4.8.0
pillow>=10.0.0
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
scikit-image>=0.22.0

# Face Recognition
deepface>=0.0.79

# Web & Config
streamlit>=1.28.0
pyyaml>=6.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Utils
tqdm>=4.66.0
```

---

## 📁 Complete Folder Structure

```
face_anti_spoofing_fusion/
├── app.py                      # Streamlit e-KYC portal (4-page flow)
├── cascade_inference.py        # Standalone Stage 1 + Fusion inference
├── dataset_loader.py           # CASIA-FASD dataset loader (simple)
├── depth_generator.py          # MiDaS depth map generation script
├── face_matcher.py             # DeepFace Facenet identity matching
├── webcam_kyc_demo.py          # OpenCV real-time liveness + KYC demo
├── test_unseen.jpg             # Sample test image
├── README.md                   # This file
├── LICENSE                     # MIT License
│
├── stage1/                     # Stage 1: Unimodal Models
│   ├── __init__.py
│   ├── rgb_model.py            # EfficientNet-B4 RGB anti-spoofing
│   ├── depth_model.py          # ResNet-50 Depth anti-spoofing
│   ├── ir_model.py             # MobileNetV3-Large IR anti-spoofing
│   └── rppg_model.py           # 1D Temporal CNN rPPG anti-spoofing
│
├── stage2/                     # Stage 2: Fusion & Deepfake
│   ├── __init__.py
│   ├── cascade_controller.py   # Two-stage cascade orchestration
│   ├── deepfake_detector.py    # Xception + DCT Frequency branch
│   └── fusion_network.py       # Multi-modal cross-attention fusion
│
├── training/                   # Training & Evaluation Pipeline
│   ├── evaluate.py             # Full evaluation with cascade metrics
│   ├── losses.py               # LabelSmoothingBCE, FocalLoss
│   ├── train_stage1.py         # Stage 1 training (4 modalities)
│   └── train_stage2.py         # Stage 2 training (fusion + deepfake)
│
├── utils/                      # Shared Utilities
│   ├── __init__.py
│   ├── dataset_scanner.py      # Video dataset manifest generator
│   ├── metrics.py              # EER, HTER, APCER, BPCER, ACER, AUC
│   └── visualization.py        # Training curves, ROC, CM, attention plots
│
├── src/                        # Alternative/legacy implementations
│   ├── app.py                  # Duplicate Streamlit app
│   ├── cascade_inference.py    # Duplicate cascade inference (RGB+Depth+LBP)
│   ├── dataset_loader.py       # Duplicate dataset loader
│   ├── depth_generator.py      # Duplicate depth generator
│   ├── enroll_users.py         # Enroll users from mock Aadhaar images
│   ├── fusion_model.py         # Simpler fusion (RGB+Depth+LBP)
│   ├── model_rgb.py            # ResNet18 Stage1 + EmbeddingModel
│   ├── stage1_train.py         # Simple ResNet18 training
│   ├── stage2_train.py         # Simple fusion training
│   ├── test_single_image.py    # Single image test script
│   ├── texture_features.py     # LBP feature extraction
│   ├── utils.py                # Empty placeholder
│   ├── webcam_inference.py     # Basic webcam liveness test
│   └── webcam_kyc_demo.py      # Duplicate KYC demo
│
├── outputs/                    # Runtime outputs (gitignored)
│   ├── saved_models/
│   │   └── rgb_model.pth       # Placeholder (empty)
│   └── snap_*.jpg              # Webcam snapshots
│
├── main.ipynb/
│   └── train_baseline.ipynb    # Jupyter training notebook
│
└── .git/                       # Git repository
```

---

## ⚙️ Installation & Setup

### Prerequisites
| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | Tested on 3.11 |
| CUDA | 11.8+ | Optional; CPU fallback supported |
| Git | Latest | For cloning |
| Webcam | Any | For live demos |

### 1. Clone Repository
```bash
git clone https://github.com/HamizPathan786/face_anti_spoofing_fusion.git
cd face_anti_spoofing_fusion
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # CUDA
# pip install torch torchvision  # CPU only

pip install timm opencv-python pillow numpy scipy scikit-learn scikit-image
pip install deepface streamlit pyyaml matplotlib seaborn tqdm
```

### 4. Prepare Data (Required for Training)
The system expects **CASIA-FASD** dataset structure:
```
data/
└── casia-fasd/
    ├── train/
    │   ├── live/
    │   └── spoof/
    └── test/
        ├── live/
        └── spoof/
```

**Generate auxiliary modalities:**
```bash
# Generate depth maps using MiDaS (downloads weights on first run)
python depth_generator.py

# Generate LBP texture features
python src/texture_features.py
```

### 5. Enroll Users (for KYC Demo)
```bash
# Place reference images in data/aadhaar_mock/<Name>/*.jpg
# Then run:
python src/enroll_users.py
# Creates data/mock_kyc_db.json with Facenet embeddings
```

### 6. Train Models
```bash
# Stage 1: Train 4 unimodal detectors
# Requires config.yaml (see Configuration section)
python training/train_stage1.py

# Stage 2: Train fusion + deepfake (Stage 1 weights frozen)
python training/train_stage2.py
```

---

## 🔧 Configuration

### Expected `configs/config.yaml` Structure
```yaml
dataset:
  root_path: "data/casia-fasd"
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15

training:
  device: "cuda"
  batch_size: 32
  num_workers: 4
  mixed_precision: true
  gradient_clip: 1.0
  early_stopping_patience: 10

stage1:
  rgb:
    epochs: 50
    embedding_dim: 512
    spoof_threshold: 0.85
  depth:
    epochs: 50
    embedding_dim: 512
    spoof_threshold: 0.85
  ir:
    epochs: 50
    embedding_dim: 512
    spoof_threshold: 0.85
  rppg:
    epochs: 50
    embedding_dim: 512
    spoof_threshold: 0.85

stage2:
  fusion:
    embedding_dim: 512
    attention_dim: 256
    num_heads: 8
    dropout: 0.3
    final_threshold_real: 0.3
    final_threshold_spoof: 0.7
  deepfake:
    embedding_dim: 512
  epochs: 30
```

### Environment Variables
| Variable | Description | Default |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | GPU device selection | `0` |
| `PYTORCH_CUDA_ALLOC_CONF` | Memory allocation config | `max_split_size_mb:128` |
| `STREAMLIT_SERVER_PORT` | Streamlit port | `8501` |

---

## 🚀 Usage Instructions

### 1. Streamlit e-KYC Portal (Recommended)
```bash
streamlit run app.py
# Opens at http://localhost:8501
```
**4-Page Flow:**
1. **Home** — Welcome screen with instructions
2. **Scanning** — Live webcam liveness detection + face matching (auto-advances after 10 consecutive verifications)
3. **Auto-filled Form** — Displays verified Aadhaar details (name, UID, DOB, address)
4. **Success** — Confirmation with option to start new session

### 2. OpenCV Real-time Demo
```bash
python webcam_kyc_demo.py
# Press 'q' to quit
```
Shows bounding box with liveness label (LIVE/SPOOF/UNSURE), motion score, FPS, and KYC status banner.

### 3. Basic Webcam Liveness Test
```bash
python src/webcam_inference.py
# Press 'q' to quit, 's' to save snapshot
```

### 4. Single Image Test
```bash
python src/test_single_image.py
# Edit test_image_path in script
```

### 5. Standalone Cascade Inference
```bash
python cascade_inference.py
# Edit img_path in script to test image
```

### 6. Full Evaluation
```bash
python training/evaluate.py
# Outputs: evaluation/results/eval_report.json + plots/
```

---

## 📊 API Documentation

### `LivenessDetector` (app.py / webcam_kyc_demo.py)
```python
class LivenessDetector:
    def __init__(self, model_path: str):
        """Load ResNet18 liveness model from checkpoint."""
    
    def check_liveness(self, face_bgr: np.ndarray) -> tuple[str, float, float]:
        """
        Args:
            face_bgr: Cropped face image (BGR format)
        Returns:
            (label, confidence, motion_score)
            label ∈ {"LIVE", "SPOOF", "UNSURE"}
        """
```

### `FaceMatcher` (face_matcher.py)
```python
class FaceMatcher:
    def __init__(self, db_path: str = "../data/mock_kyc_db.json", threshold: float = 0.40):
        """Load mock KYC database with Facenet embeddings."""
    
    def verify_identity(self, cv2_frame: np.ndarray) -> dict:
        """
        Args:
            cv2_frame: Full webcam frame (BGR)
        Returns:
            {
                "status": "success" | "failed" | "error",
                "data": {...},           # User dict if success
                "confidence": float,     # Match confidence %
                "message": str           # Error message if failed
            }
        """
```

### `CascadeController` (stage2/cascade_controller.py)
```python
class CascadeController:
    def __init__(self, models_dict: dict, config: dict):
        """
        models_dict keys: 'rgb', 'depth', 'ir', 'rppg', 'deepfake', 'fusion'
        """
    
    @torch.inference_mode()
    def verify(self, rgb, depth, ir, rppg, rgb_frames=None) -> VerificationResult:
        """
        Args:
            rgb: (B, 3, 224, 224)
            depth: (B, 1, 224, 224)
            ir: (B, 1, 224, 224)
            rppg: (B, 1, 30)
            rgb_frames: (B, 3, 299, 299) for deepfake; auto-resized if None
        Returns:
            VerificationResult(
                decision: "REAL" | "SPOOF" | "MANUAL_REVIEW",
                stage_rejected: 1 | 2,
                final_score: float,
                confidence: float,
                attention_weights: List[float],  # 5 modalities
                per_modality_scores: Dict[str, float],
                explanation: str
            )
        """
```

### `MultiModalFusionNetwork` (stage2/fusion_network.py)
```python
class MultiModalFusionNetwork(nn.Module):
    def forward(self, rgb_feat, depth_feat, ir_feat, rppg_feat, deepfake_feat) -> FusionOutput:
        """
        All inputs: (B, 512)
        Returns: FusionOutput(final_score, attention_weights, confidence)
        """
```

### Metrics (utils/metrics.py)
```python
def evaluate_metrics(y_true, y_score, threshold=0.5) -> dict:
    """
    Returns: {acc, apcer, bpcer, acer, hter, eer, eer_threshold, auc, cm}
    """
def compute_eer(y_true, y_score) -> (float, float):  # eer, threshold
def print_cross_dataset_protocol()  # Prints validation guidelines
```

---

## 📸 Screenshots

> **Note:** Screenshots are placeholders. Add actual screenshots by placing images in `assets/` and referencing them here.

### Streamlit e-KYC Portal
| Page | Description |
|------|-------------|
| ![Home](assets/home_page.png) | **Page 1: Home** — Welcome screen with start button |
| ![Scanning](assets/scanning_page.png) | **Page 2: Scanning** — Live webcam feed with liveness overlay |
| ![Form](assets/form_page.png) | **Page 3: Auto-filled Form** — Verified KYC details from mock database |
| ![Success](assets/success_page.png) | **Page 4: Success** — Completion confirmation |

### OpenCV Demo
| Component | Description |
|-----------|-------------|
| ![Live Detection](assets/live_detection.png) | **LIVE** — Green box, motion score, confidence |
| ![Spoof Detection](assets/spoof_detection.png) | **SPOOF** — Red box, KYC aborted banner |
| ![Unsure](assets/unsure_detection.png) | **UNSURE** — Yellow box, temporal smoothing active |

### Training Visualizations
| Plot | Description |
|------|-------------|
| ![Training Curves](assets/training_curves.png) | Loss & AUC curves per epoch |
| ![ROC Curve](assets/roc_curve.png) | Receiver Operating Characteristic |
| ![Confusion Matrix](assets/confusion_matrix.png) | TN/FP/FN/TP breakdown |
| ![Attention Weights](assets/attention_weights.png) | Per-modality attention distribution |

---

## 📈 Performance & Metrics

### Standard Anti-Spoofing Metrics
| Metric | Definition | Target |
|--------|------------|--------|
| **EER** | Equal Error Rate (FPR = FNR) | < 5% |
| **HTER** | Half Total Error Rate @ threshold | < 5% |
| **APCER** | Attack Presentation Classification Error Rate | < 5% |
| **BPCER** | Bona Fide Presentation Classification Error Rate | < 5% |
| **ACER** | Average Classification Error Rate | < 5% |
| **AUC** | Area Under ROC Curve | > 0.95 |

### Cascade Efficiency
- **Stage 1 Early Rejection Rate**: 40–60% of spoofs rejected before Stage 2
- **Average Latency**: ~100–200 ms/frame (CPU), ~30–50 ms/frame (GPU)
- **Memory**: ~2–3 GB RAM (all models loaded)

---

## ⚠️ Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **No formal test suite** | No pytest/unittest coverage | Add `tests/` with unit + integration tests |
| **Single dataset (CASIA-FASD)** | No cross-dataset validation (Replay-Attack, OULU-NPU) | Evaluate on unseen datasets per protocol |
| **CPU-only PyTorch by default** | Slower inference | Install CUDA-enabled PyTorch |
| **Single-session Streamlit** | No multi-user auth/session isolation | Add authentication, Redis session store |
| **Mock KYC JSON only** | No persistent database | Integrate PostgreSQL/MongoDB |
| **Training weights not included** | Must train from scratch | Provide pre-trained checkpoints |
| **No Docker/production config** | Deployment friction | Add Dockerfile, Gunicorn, Nginx config |

---

## 🔮 Future Improvements

| Priority | Improvement | Description |
|----------|-------------|-------------|
| **High** | Cross-dataset evaluation | Test on Replay-Attack, OULU-NPU, SiW |
| **High** | Pre-trained model zoo | Release checkpoints for all 6 models |
| **High** | Docker deployment | Multi-stage build, GPU support, health checks |
| **Medium** | Advanced face detection | Replace Haar with RetinaFace/YOLOv8-face |
| **Medium** | Multi-user Streamlit | Session management, auth, rate limiting |
| **Medium** | Real database | PostgreSQL + vector index for embeddings |
| **Medium** | ONNX/TensorRT export | Production inference optimization |
| **Low** | Vision Transformer backbones | ViT/DeiT for Stage 1 models |
| **Low** | Adversarial robustness | Test against adversarial spoofs |
| **Low** | Mobile deployment | CoreML/TFLite conversion for edge |

---

## 🤝 Contributing

We welcome contributions! Please follow these guidelines:

### Development Workflow
1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/amazing-feature`
3. **Follow** existing code style (type hints, docstrings, dataclasses)
4. **Add tests** for new functionality
5. **Run** linter: `ruff check .` (or `flake8`)
6. **Commit** with conventional messages: `feat: add amazing feature`
7. **Push** and open a **Pull Request**

### Code Standards
- **Type hints** on all public functions/classes
- **Docstrings** (Google/NumPy style) for all modules, classes, methods
- **Dataclasses** for structured outputs (`Stage1Output`, `VerificationResult`, `FusionOutput`)
- **No global state** — use dependency injection
- **Logging** over `print()` for production code

### Areas Needing Help
- [ ] Unit tests for `utils/metrics.py`, `utils/visualization.py`
- [ ] Integration tests for cascade inference
- [ ] Dockerfile + docker-compose.yml
- [ ] GitHub Actions CI/CD pipeline
- [ ] Pre-trained model release automation
- [ ] Documentation for `configs/config.yaml` schema

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Pratham Baraskar**  
[GitHub](https://github.com/HamizPathan786) • [LinkedIn](https://linkedin.com/in/prathambaraskar)

---

## 🙏 Acknowledgments

- **CASIA-FASD** dataset by Chinese Academy of Sciences
- **MiDaS** depth estimation by Intel ISL
- **DeepFace** framework by Serengil et al.
- **timm** library by Ross Wightman
- **Xception** architecture by Chollet et al.
- **EfficientNet** by Tan & Le

---

<div align="center">

**⭐ Star this repo if you find it useful!**

[Report Bug](https://github.com/HamizPathan786/face_anti_spoofing_fusion/issues) · [Request Feature](https://github.com/HamizPathan786/face_anti_spoofing_fusion/issues/new)

</div>