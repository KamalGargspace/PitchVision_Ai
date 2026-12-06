# PITCHVISION AI — Intelligent Football Foul Detection & VAR Analysis

PITCHVISION AI is a full-stack multi-view football foul detection and Video Assistant Referee (VAR) analysis platform built on the SoccerNet-MVFoul dataset. It connects trained multi-task spatio-temporal deep learning models to a clean, interactive web workspace for multi-angle foul classification and model benchmarking.

---

## Project Structure

```text
PitchVision_Ai/
├── backend/                     # FastAPI inference & analytics server
│   ├── main.py                  # REST API endpoints (/api/health, /api/predict, /api/compare, etc.)
│   ├── model_service.py         # PyAV preprocessing & PyTorch multi-view checkpoint inference
│   ├── metrics_service.py       # Reads outputs/ CSV, JSON, classification reports, and graphs
│   ├── history_store.py         # Lightweight JSON persistence for prediction history
│   └── requirements.txt         # Backend Python dependencies
├── frontend/                    # React + Vite + TypeScript + Tailwind CSS UI
│   ├── src/
│   │   ├── components/          # Navigation shell & UI primitives
│   │   ├── pages/               # Dashboard, Analyze Match, Comparison, Analytics, History, About
│   │   ├── services/api.ts      # Typed API & multi-file upload progress client
│   │   └── types/api.ts         # Shared TypeScript interfaces
│   └── package.json
├── external_uniformerv2/        # UniFormerV2 backbone modules
├── outputs/                     # Evaluation metrics, training CSVs, graphs, and local checkpoints
├── scripts/                     # Training & evaluation scripts
├── src/                         # Dataset loader & multi-task model definitions
└── CONTRIBUTING_MODELS.md       # Guide for collaborators adding new models and stats
```

---

## Key Features

1. **Dashboard**: Training & evaluation KPIs sourced directly from `outputs/`, model overview cards, and performance comparison charts.
2. **Analyze Match (Multi-View VAR Workspace)**:
   - Upload **2–3 camera angle clips** (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`) of the same match incident (single-clip upload also supported).
   - Synchronized multi-angle playback preview.
   - Real-time PyTorch multi-view feature fusion (`mean + max` pooling across camera angles) returning one unified **Foul / Action** class (8 classes) and **Offence & Card Severity** verdict (4 classes), confidence scores, Top-2 candidates, and full probability breakdowns.
   - Single-model inference or side-by-side **Compare Both** mode.
3. **Model Comparison**: Grouped test metric charts, epoch curves, confusion matrices, metric comparison table, and dynamically computed **"Which Model Performs Better?"** breakdown.
4. **Training Analytics**: Per-model tabs with interactive loss/accuracy charts, checkpoint stats, per-class test reports, and epoch history tables.
5. **Prediction History**: Searchable, filterable log of completed multi-view analyses with detail modal and deletion.
6. **About Project**: Technical overview of the dataset, architectures, workflow pipeline, and VAR decision-support notice.

---

## Setup & Execution

### 0. Model Checkpoints

Because trained `.pt` checkpoints exceed GitHub's 100 MB file limit, place your trained checkpoint files locally in:
- `outputs/mvit_v2_s/checkpoints/best_model.pt`
- `outputs/uniformerv2_b16/checkpoints/best_model.pt`

### 1. Backend Setup (FastAPI + PyTorch)

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

cd backend
uvicorn main:app --host 127.0.0.1 --port 8001
```

> On startup, the backend preloads the trained checkpoints into memory once so inference requests do not reload weights.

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

## Collaborating & Adding New Models

See [CONTRIBUTING_MODELS.md](./CONTRIBUTING_MODELS.md) for instructions on adding new model architectures, `outputs/<model_id>/` training/test stats, and pushing updates without exceeding GitHub file size limits.
