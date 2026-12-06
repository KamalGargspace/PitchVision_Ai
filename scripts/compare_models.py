import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.dataset import MultiViewFoulDataset, ACTION_CLASSES, SEVERITY_CLASSES
from models.mvit_model import MViTMultiTask
from models.uniformer_model import UniFormerV2MultiTask

DATASET_ROOT = os.environ["DATASET_ROOT"]

MVIT_OUT = os.path.join(ROOT, "outputs", "mvit_v2_s")
UNIF_OUT = os.path.join(ROOT, "outputs", "uniformerv2_b16")
COMP_DIR = os.path.join(ROOT, "outputs", "comparison")

for d in [
    os.path.join(MVIT_OUT, "graphs"),
    os.path.join(MVIT_OUT, "metrics"),
    os.path.join(UNIF_OUT, "graphs"),
    os.path.join(UNIF_OUT, "metrics"),
    COMP_DIR
]:
    os.makedirs(d, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_test(model, ckpt_path, frames):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = MultiViewFoulDataset(DATASET_ROOT, "Test", frames=frames, image_size=224, views=2)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

    y_act, p_act, y_sev, p_sev = [], [], [], []
    for videos, severity, action, _ in loader:
        videos = videos.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
            sev_logits, act_logits = model(videos)
        y_act.extend(action.tolist())
        p_act.extend(act_logits.argmax(1).cpu().tolist())
        y_sev.extend(severity.tolist())
        p_sev.extend(sev_logits.argmax(1).cpu().tolist())

    return np.array(y_act), np.array(p_act), np.array(y_sev), np.array(p_sev)


def plot_cm(y_true, y_pred, labels, title, save_paths):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))), normalize="true")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm[i, j] > 0.5 else "black",
                fontsize=8.5
            )
    plt.tight_layout()
    for p in save_paths:
        plt.savefig(p, dpi=200)
    plt.close()


def plot_single_history(hist_df, model_name, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["valid_loss"], marker="s", label="Val Loss")
    axes[0].set_title(f"{model_name}: Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["valid_action_bal_acc"], marker="o", label="Action Bal Acc")
    axes[1].plot(hist_df["epoch"], hist_df["valid_severity_bal_acc"], marker="s", label="Severity Bal Acc")
    axes[1].plot(hist_df["epoch"], hist_df["valid_score"], marker="^", linewidth=2, label="Combined Score")
    axes[1].set_title(f"{model_name}: Validation Balanced Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# 1. Run Test Inference for Both Models
mvit_ckpt = os.path.join(MVIT_OUT, "checkpoints", "best_model.pt")
unif_ckpt = os.path.join(UNIF_OUT, "checkpoints", "best_model.pt")

mvit_model = MViTMultiTask(num_actions=len(ACTION_CLASSES), num_severities=len(SEVERITY_CLASSES), pretrained=False)
unif_model = UniFormerV2MultiTask(num_actions=len(ACTION_CLASSES), num_severities=len(SEVERITY_CLASSES), frames=8)

m_ya, m_pa, m_ys, m_ps = predict_test(mvit_model, mvit_ckpt, frames=16)
u_ya, u_pa, u_ys, u_ps = predict_test(unif_model, unif_ckpt, frames=8)


def get_row(name, ya, pa, ys, ps):
    return {
        "Model": name,
        "Action_Acc": accuracy_score(ya, pa),
        "Action_Bal_Acc": balanced_accuracy_score(ya, pa),
        "Action_Macro_F1": f1_score(ya, pa, average="macro", zero_division=0),
        "Severity_Acc": accuracy_score(ys, ps),
        "Severity_Bal_Acc": balanced_accuracy_score(ys, ps),
        "Severity_Macro_F1": f1_score(ys, ps, average="macro", zero_division=0),
        "Combined_Bal_Acc": (balanced_accuracy_score(ya, pa) + balanced_accuracy_score(ys, ps)) / 2.0
    }


df_comp = pd.DataFrame([
    get_row("MViT-v2-S (16f)", m_ya, m_pa, m_ys, m_ps),
    get_row("UniFormerV2-B/16 (8f)", u_ya, u_pa, u_ys, u_ps),
])
df_comp.to_csv(os.path.join(COMP_DIR, "model_comparison.csv"), index=False)
df_comp.to_json(os.path.join(COMP_DIR, "model_comparison.json"), orient="records", indent=4)

print("\n=== TEST SET MODEL COMPARISON ===")
print(df_comp.to_string(index=False))

# 2. Save Per-Class Classification Reports in both model folders & comparison folder
for name, out_dir, ya, pa, ys, ps in [
    ("MViT-v2-S", MVIT_OUT, m_ya, m_pa, m_ys, m_ps),
    ("UniFormerV2-B/16", UNIF_OUT, u_ya, u_pa, u_ys, u_ps)
]:
    report_text = (
        f"================ {name} ================\n"
        f"--- ACTION CLASSIFICATION ---\n"
        f"{classification_report(ya, pa, target_names=ACTION_CLASSES, zero_division=0)}\n"
        f"--- SEVERITY CLASSIFICATION ---\n"
        f"{classification_report(ys, ps, target_names=SEVERITY_CLASSES, zero_division=0)}\n"
    )
    with open(os.path.join(out_dir, "metrics", "classification_report.txt"), "w") as f:
        f.write(report_text)

with open(os.path.join(COMP_DIR, "all_classification_reports.txt"), "w") as f:
    for p in [
        os.path.join(MVIT_OUT, "metrics", "classification_report.txt"),
        os.path.join(UNIF_OUT, "metrics", "classification_report.txt")
    ]:
        with open(p) as rf:
            f.write(rf.read() + "\n")

# 3. Save Individual & Combined Learning Curves
mvit_hist = pd.read_csv(os.path.join(MVIT_OUT, "history.csv"))
unif_hist = pd.read_csv(os.path.join(UNIF_OUT, "history.csv"))

plot_single_history(mvit_hist, "MViT-v2-S", os.path.join(MVIT_OUT, "graphs", "training_curves.png"))
plot_single_history(unif_hist, "UniFormerV2-B/16", os.path.join(UNIF_OUT, "graphs", "training_curves.png"))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
plots = [
    ("valid_loss", "Validation Loss (Lower is Better)", "Loss"),
    ("valid_score", "Combined Validation Balanced Accuracy", "Score"),
    ("valid_action_bal_acc", "Validation Action Balanced Accuracy", "Balanced Acc"),
    ("valid_severity_bal_acc", "Validation Severity Balanced Accuracy", "Balanced Acc"),
]
for ax, (col, title, ylabel) in zip(axes.flat, plots):
    ax.plot(mvit_hist["epoch"], mvit_hist[col], marker="o", linewidth=2, label="MViT-v2-S")
    ax.plot(unif_hist["epoch"], unif_hist[col], marker="s", linewidth=2, label="UniFormerV2-B/16")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(COMP_DIR, "learning_curves_comparison.png"), dpi=200)
plt.close()

# 4. Save Grouped Bar Chart of Final Test Metrics
metrics_cols = [
    "Action_Acc", "Action_Bal_Acc", "Action_Macro_F1",
    "Severity_Acc", "Severity_Bal_Acc", "Severity_Macro_F1", "Combined_Bal_Acc"
]
x = np.arange(len(metrics_cols))
width = 0.36

fig, ax = plt.subplots(figsize=(13, 6))
rects1 = ax.bar(x - width/2, df_comp.loc[0, metrics_cols], width, label="MViT-v2-S", color="#2563eb")
rects2 = ax.bar(x + width/2, df_comp.loc[1, metrics_cols], width, label="UniFormerV2-B/16", color="#059669")

ax.set_ylabel("Score")
ax.set_title("Test Set Performance: MViT-v2-S vs UniFormerV2-B/16", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(metrics_cols, rotation=20, ha="right")
ax.set_ylim(0, max(df_comp[metrics_cols].max()) * 1.2)
ax.grid(axis="y", alpha=0.3)
ax.legend()

for rect in list(rects1) + list(rects2):
    h = rect.get_height()
    ax.annotate(
        f"{h:.3f}",
        xy=(rect.get_x() + rect.get_width()/2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center", va="bottom", fontsize=8
    )

plt.tight_layout()
plt.savefig(os.path.join(COMP_DIR, "test_metrics_bar_comparison.png"), dpi=200)
plt.close()

# 5. Save Confusion Matrices in both individual model folders & comparison folder
plot_cm(
    m_ya, m_pa, ACTION_CLASSES,
    "MViT-v2-S: Action Confusion Matrix (Test)",
    [os.path.join(MVIT_OUT, "graphs", "cm_action.png"), os.path.join(COMP_DIR, "cm_mvit_action.png")]
)
plot_cm(
    u_ya, u_pa, ACTION_CLASSES,
    "UniFormerV2-B/16: Action Confusion Matrix (Test)",
    [os.path.join(UNIF_OUT, "graphs", "cm_action.png"), os.path.join(COMP_DIR, "cm_uniformer_action.png")]
)
plot_cm(
    m_ys, m_ps, SEVERITY_CLASSES,
    "MViT-v2-S: Severity Confusion Matrix (Test)",
    [os.path.join(MVIT_OUT, "graphs", "cm_severity.png"), os.path.join(COMP_DIR, "cm_mvit_severity.png")]
)
plot_cm(
    u_ys, u_ps, SEVERITY_CLASSES,
    "UniFormerV2-B/16: Severity Confusion Matrix (Test)",
    [os.path.join(UNIF_OUT, "graphs", "cm_severity.png"), os.path.join(COMP_DIR, "cm_uniformer_severity.png")]
)

print("\nAll graphs and metrics saved successfully!")
