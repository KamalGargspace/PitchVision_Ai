# Adding New Models & Stats (Partner Guide)

This repository is structured so collaborators can train additional multi-view video architectures on SoccerNet-MVFoul and plug them cleanly into **PITCHVISION AI**.

Currently integrated models:
- Live Inference + Analytics (`6`):
  - `mvit_v2_s` (`src/models/mvit_model.py`, `outputs/mvit_v2_s/`)
  - `uniformerv2_b16` (`src/models/uniformer_model.py`, `outputs/uniformerv2_b16/`)
  - `vjepa2_base` (`src/models/vjepa_model.py`, `outputs/vjepa2_base/`)
  - `videomae_base` (`src/models/videomae_model.py`, `outputs/videomae_base/`)
  - `slowfast_r50` (`src/models/slowfast_model.py`, `outputs/slowfast_r50/`)
  - `tc_clip` (`src/models/tc_clip_model.py`, `outputs/tc_clip/`)
- Stats-Only Benchmarks (`2`):
  - `r3d_18` (`outputs/r3d_18/`)
  - `r2plus1d_18` (`outputs/r2plus1d_18/`)

---

## 1. Folder Structure for a New Model

When adding a new trained model (for example, `timesformer_b16` or `xclip_b16`):

1. **Model Definition** (`src/models/<your_model>.py`):
   - Define a PyTorch `nn.Module` whose `forward(videos)` accepts shape `(B, V, C, T, 224, 224)` (multi-view tensor with `V` camera angles) and returns `(severity_logits, action_logits)`:
     - `severity_logits`: shape `(B, 4)` matching `SEVERITY_CLASSES` (`No offence`, `Offence + No card`, `Offence + Yellow card`, `Offence + Red card`)
     - `action_logits`: shape `(B, 8)` matching `ACTION_CLASSES` (`Tackling`, `Standing tackling`, `High leg`, `Holding`, `Pushing`, `Elbowing`, `Challenge`, `Dive`)
   - If using VARS multi-view pooling, reuse `MVAggregate` from `src/models/vars_aggregate.py`.
2. **Training Script** (`scripts/train_<your_model>.py` or `.ipynb`):
   - Keep existing scripts untouched.
3. **Training & Evaluation Outputs** (`outputs/<model_id>/`):
   Include these lightweight files (all safe to push to GitHub):
   - `outputs/<model_id>/history.csv` — normalized `0..1` metrics with `epoch` plus any recorded fields (`train_loss`, `valid_loss`, `train_action_acc`, `train_action_bal_acc`, `valid_action_acc`, `valid_action_bal_acc`, `valid_action_f1`, `valid_severity_acc`, `valid_severity_bal_acc`, `valid_severity_f1`, `valid_score`).
   - `outputs/<model_id>/test_metrics.json` — normalized `0..1` metrics (`action_accuracy`, `action_balanced_accuracy`, `severity_accuracy`, `severity_balanced_accuracy`, and optional `action_f1_macro`, `severity_f1_macro`, `combined_balanced_accuracy`).
   - `outputs/<model_id>/metrics/classification_report.txt` *(optional)* — scikit-learn per-class classification report for Action and Severity.
   - `outputs/<model_id>/graphs/` *(optional)* — training curve PNGs.
   - `outputs/<model_id>/checkpoints/.gitkeep` — placeholder for `best_model.pt` / `best_model.pth.tar`.
4. **Backend Registration**:
   - Register the new model in `MODEL_SPECS` inside `backend/model_service.py` (with its `frames`, `mean`, `std`, `resize_mode`, and loader) and `MODEL_CATALOG` inside `backend/metrics_service.py`. The frontend reads both dynamically.

---

## 2. Sharing Model Checkpoints (`.pt` / `.pth.tar` Files)

GitHub rejects files larger than **100 MB** in regular Git commits. All `*.pt`, `*.pth`, `*.pth.tar`, `*.tar`, and `*.pyth` files are excluded in `.gitignore`.

- **Do not** force-add checkpoint files into Git commits.
- Upload `best_model.pt` / `best_model.pth.tar` to **GitHub Releases** (supports up to **2 GB per file** for free; rename files like `slowfast_r50_best_model.pt`, `tc_clip_best_model.pt`) or Hugging Face / Google Drive.
- Locally, place the downloaded weights inside `outputs/<model_id>/checkpoints/`.

---

## 3. Git Collaboration Workflow

```bash
# 1. Pull latest changes
git pull origin main

# 2. Add your model code, backend registry edits, and outputs/<model_id>/ stats
git add src/models/ scripts/ backend/ outputs/<model_id>/

# 3. Verify no large checkpoint binaries are staged
git status

# 4. Commit and push
git commit -m "Add <model_id> architecture and evaluation stats"
git push origin main
```
