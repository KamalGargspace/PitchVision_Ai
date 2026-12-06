# Adding New Models & Stats (Partner Guide)

This repository is structured so multiple collaborators can train different video architectures on SoccerNet-MVFoul and push their model code and evaluation statistics for integration into **PITCHVISION AI**.

---

## 1. Folder Structure for a New Model

When adding a new trained model (for example, `slowfast_r50` or `videomae_b16`):

1. **Model Definition** (`src/models/<your_model>.py`):
   - Define a PyTorch `nn.Module` whose `forward(videos)` accepts shape `(B, V, C, T, 224, 224)` (multi-view tensor with `V` camera angles) and returns `(severity_logits, action_logits)` with:
     - `severity_logits`: shape `(B, 4)` matching `SEVERITY_CLASSES` (`No offence`, `Offence + No card`, `Offence + Yellow card`, `Offence + Red card`)
     - `action_logits`: shape `(B, 8)` matching `ACTION_CLASSES` (`Tackling`, `Standing tackling`, `High leg`, `Holding`, `Pushing`, `Elbowing`, `Challenge`, `Dive`)
2. **Training Script** (`scripts/train_<your_model>.py`):
   - Keep existing scripts untouched.
3. **Training & Evaluation Outputs** (`outputs/<model_id>/`):
   Include these files (all lightweight, safe to push to GitHub):
   - `outputs/<model_id>/history.csv` — columns: `epoch,train_loss,valid_loss,valid_action_acc,valid_action_bal_acc,valid_action_f1,valid_severity_acc,valid_severity_bal_acc,valid_severity_f1,valid_score`
   - `outputs/<model_id>/test_metrics.json` — keys: `action_accuracy`, `action_balanced_accuracy`, `action_f1_macro`, `severity_accuracy`, `severity_balanced_accuracy`, `severity_f1_macro`
   - `outputs/<model_id>/metrics/classification_report.txt` — scikit-learn classification report for Action and Severity
   - `outputs/<model_id>/graphs/` — training curves & confusion matrix PNGs
   - `outputs/<model_id>/checkpoints/.gitkeep` — placeholder for `best_model.pt`

---

## 2. Sharing Model Checkpoints (`.pt` Files)

GitHub rejects files larger than **100 MB**. All `*.pt` / `*.pth` / `*.pyth` files are excluded in `.gitignore`.

- **Do not** force-add `.pt` files into Git commits.
- Share `outputs/<model_id>/checkpoints/best_model.pt` via Google Drive, Hugging Face Hub, or OneDrive and place the downloaded checkpoint into `outputs/<model_id>/checkpoints/best_model.pt` locally.

---

## 3. Git Collaboration Workflow

```bash
# 1. Pull latest changes
git pull origin main

# 2. Add your new model files and outputs/<model_id>/ stats
git add src/models/ scripts/ outputs/<model_id>/

# 3. Verify no large .pt files are staged
git status

# 4. Commit and push
git commit -m "Add <model_id> architecture and evaluation stats"
git push origin main
```
