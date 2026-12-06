# PITCHVISION AI — Intelligent Football Foul Detection & VAR Analysis

PITCHVISION AI is a full-stack multi-view football foul detection and Video Assistant Referee (VAR) analysis platform built on the SoccerNet-MVFoul dataset. It connects **6 live inference multi-task spatio-temporal deep learning models** and benchmarks **8 trained architectures** (`6` with local checkpoints + `2` historical stats-only 3D CNN baselines) inside an interactive web workspace.

---

## Supported & Benchmarked Models

### Live Inference + Analytics (`6` Models)

| Model ID | Architecture | Frames / View | Preprocessing | Checkpoint Path (Local) |
| :--- | :--- | :---: | :--- | :--- |
| `mvit_v2_s` | Multiscale Vision Transformer (`MViT-v2-S`) | 16 | Trilinear `224×224`, Dataset mean/std | `outputs/mvit_v2_s/checkpoints/best_model.pt` |
| `uniformerv2_b16` | UniFormerV2-B/16 (CLIP-Pretrained) | 8 | Trilinear `224×224`, internal CLIP norm | `outputs/uniformerv2_b16/checkpoints/best_model.pt` |
| `vjepa2_base` | V-JEPA 2.1 ViT-B/16 (`MVAggregate` Attention) | 16 | Resize `256` + CenterCrop `224`, ImageNet norm | `outputs/vjepa2_base/checkpoints/best_model.pth.tar` |
| `videomae_base` | VideoMAE-B/16 (`MVAggregate` Attention) | 16 | Resize `256` + CenterCrop `224`, ImageNet norm | `outputs/videomae_base/checkpoints/best_model.pth.tar` |
| `slowfast_r50` | SlowFast ResNet-50 (Dual-Pathway Max Fusion) | 32 | Bilinear `224×224`, Dataset mean/std | `outputs/slowfast_r50/checkpoints/best_model.pt` |
| `tc_clip` | TC-CLIP ViT-B/16 (Temporal Contextualization + Max Fusion) | 16 | Bilinear `224×224`, CLIP norm | `outputs/tc_clip/checkpoints/best_model.pt` |

### Benchmark Stats Only (`2` Additional Models)

| Model ID | Architecture | Source Artifacts | Status |
| :--- | :--- | :--- | :--- |
| `r3d_18` | 3D ResNet-18 (Spatiotemporal Conv + Max Fusion) | `outputs/r3d_18/{history.csv, test_metrics.json}` | Included in Dashboard, Model Comparison, & Analytics (no checkpoint weights present) |
| `r2plus1d_18` | Factorized (2+1)D ResNet-18 (Max Fusion) | `outputs/r2plus1d_18/{history.csv, test_metrics.json}` | Included in Dashboard, Model Comparison, & Analytics (no checkpoint weights present) |

### Test Split Benchmark Summary

| Model | Action Acc | Action Bal Acc | Action Macro F1 | Severity Acc | Severity Bal Acc | Severity Macro F1 | Combined Bal Acc | Min Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VideoMAE Base** | **60.96%** | **43.41%** | — | **62.15%** | **38.73%** | — | **41.07%** | — |
| **SlowFast-R50** | 44.13% | 25.83% | 25.47% | 54.25% | 37.06% | **34.84%** | 31.44% | 2.8780 |
| **TC-CLIP** | 46.15% | 27.76% | 25.56% | 49.80% | 34.42% | 32.77% | 31.09% | 2.4839 |
| **R3D-18** | 40.08% | 27.55% | 24.00% | 47.77% | 32.99% | 30.18% | 30.27% | 3.0010 |
| **V-JEPA 2.1 Base** | 54.58% | 30.41% | **31.44%** | 53.78% | 28.79% | 26.65% | 29.60% | **2.3592** |
| **MViT-v2-S** | 50.20% | 28.60% | 28.43% | 54.18% | 30.16% | 30.43% | 29.38% | 2.7776 |
| **R(2+1)D-18** | 42.11% | 25.67% | 23.65% | 53.04% | 28.96% | 26.74% | 27.32% | 2.9430 |
| **UniFormerV2-B16** | 42.63% | 12.50% | 7.47% | 60.96% | 25.00% | 18.94% | 18.75% | 3.0939 |

---

## Project Structure

```text
PitchVision_Ai/
├── backend/                         # FastAPI inference & analytics server
│   ├── main.py                      # REST API endpoints (/api/health, /api/predict, /api/compare, etc.)
│   ├── model_service.py             # PyAV preprocessing & 6-model PyTorch multi-view inference
│   ├── metrics_service.py           # Reads outputs/ CSV, JSON, classification reports, and graphs
│   ├── history_store.py             # Lightweight JSON persistence for prediction history
│   └── requirements.txt             # Backend Python dependencies
├── frontend/                        # React + Vite + TypeScript + Tailwind CSS UI
│   ├── src/
│   │   ├── components/              # Navigation shell & UI primitives
│   │   ├── pages/                   # Dashboard, Analyze Match, Comparison, Analytics, History, About
│   │   ├── services/api.ts          # Typed API & multi-file upload progress client
│   │   └── types/api.ts             # Shared TypeScript interfaces
│   └── package.json
├── external_uniformerv2/            # UniFormerV2 backbone modules
├── external_vjepa2/                 # V-JEPA 2.1 ViT backbone modules
├── external_tc_clip/                # TC-CLIP visual encoder & ToMe modules
├── outputs/                         # Evaluation metrics, training CSVs/JSONs, graphs, & local checkpoints
│   ├── comparison/
│   ├── mvit_v2_s/
│   ├── uniformerv2_b16/
│   ├── vjepa2_base/
│   ├── videomae_base/
│   ├── slowfast_r50/
│   ├── tc_clip/
│   ├── r3d_18/                      # Stats-only benchmark artifacts
│   └── r2plus1d_18/                 # Stats-only benchmark artifacts
├── scripts/                         # Training & evaluation scripts/notebooks
├── src/
│   ├── data/dataset.py              # SoccerNet-MVFoul dataset & class mappings
│   └── models/                      # mvit_model.py, uniformer_model.py, vjepa_model.py, videomae_model.py, slowfast_model.py, tc_clip_model.py, vars_aggregate.py
├── CONTRIBUTING_MODELS.md           # Guide for collaborators adding new models and stats
└── README.md
```

---

## Key Features

1. **Dashboard**: Project KPIs sourced directly from `outputs/`, overview cards for all 8 evaluated models (6 live runnable + 2 stats-only), and multi-model performance comparison charts.
2. **Analyze Match (Multi-View VAR Workspace)**:
   - Upload **2–3 camera angle clips** (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`) of the same match incident (single-clip upload also supported).
   - Synchronized multi-angle video playback (`Play All` / `Pause All`).
   - Real-time PyTorch multi-view feature fusion across all uploaded angles returning one unified **Foul / Action** class (8 classes) and **Offence & Card Severity** verdict (4 classes), confidence scores, Top-2 candidates, and full probability breakdowns.
   - Run any single model or **Compare All 6 Live Models** on the same incident.
3. **Model Comparison**: Grouped test metric charts, epoch validation curves, 8-model metric comparison table, and dynamically computed **"Which Model Performs Better?"** breakdown.
4. **Training Analytics**: Per-model tabs across all 8 architectures with interactive loss/accuracy charts, checkpoint stats, per-class test classification reports (where available), and epoch history tables.
5. **Prediction History**: Searchable, filterable log of completed multi-view analyses with detail modal and deletion.
6. **About Project**: Technical overview of the dataset, architectures, workflow pipeline, and VAR decision-support notice.

---

## Setup & Execution

### 0. Model Checkpoints

Because trained checkpoints (`133 MB`–`1.5 GB`) exceed GitHub's 100 MB file limit, download or place the checkpoint files locally in:
- `outputs/mvit_v2_s/checkpoints/best_model.pt`
- `outputs/uniformerv2_b16/checkpoints/best_model.pt`
- `outputs/vjepa2_base/checkpoints/best_model.pth.tar`
- `outputs/videomae_base/checkpoints/best_model.pth.tar`
- `outputs/slowfast_r50/checkpoints/best_model.pt`
- `outputs/tc_clip/checkpoints/best_model.pt`

*(Check GitHub **Releases** on this repository if checkpoint assets are published there.)*

### 1. Backend Setup (FastAPI + PyTorch)

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
uvicorn main:app --host 127.0.0.1 --port 8001
```

> On startup, the backend preloads all available checkpoints into memory once so inference requests do not reload model weights.

### 2. Frontend Setup (React + Vite)

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite proxies `/api/*` and `/outputs/*` requests to `http://127.0.0.1:8001`.

### Production Build Check

```bash
cd frontend
npm run build
```

---

## API Endpoints

- `GET /api/health` — Backend & model loading status
- `GET /api/models` — Model metadata, parameter counts, and supported classes
- `GET /api/metrics` — Parsed test metrics, classification reports, 8-model comparison summary, and graph URLs
- `GET /api/training-history` — Epoch-by-epoch training history for all models
- `POST /api/predict` — Multi-angle video upload (`videos`) + `model` (`mvit_v2_s`, `uniformerv2_b16`, `vjepa2_base`, `videomae_base`, `slowfast_r50`, or `tc_clip`)
- `POST /api/compare` — Multi-angle video upload analyzed across all 6 models (or a comma-separated `models` subset)
- `GET /api/predictions` — List saved prediction history (supports `model` and `search` query params)
- `DELETE /api/predictions/{id}` — Delete a saved prediction entry

---

## Collaborating & Adding New Models

See [CONTRIBUTING_MODELS.md](./CONTRIBUTING_MODELS.md) for instructions on adding new model architectures, `outputs/<model_id>/` training/test stats, and sharing `.pt` / `.pth.tar` checkpoints via GitHub Releases.
