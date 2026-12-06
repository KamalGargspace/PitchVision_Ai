"""Parse and serve training history, test metrics, classification reports, and N-model comparison."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_CATALOG = [
    {
        "id": "mvit_v2_s",
        "folder": "mvit_v2_s",
        "name": "MViT-v2-S",
        "architecture": "Multiscale Vision Transformer (MViT-v2-S Multi-Task)",
        "frames": 16,
    },
    {
        "id": "uniformerv2_b16",
        "folder": "uniformerv2_b16",
        "name": "UniFormerV2-B16",
        "architecture": "UniFormerV2-B/16 (CLIP-Pretrained Multi-Task)",
        "frames": 8,
    },
    {
        "id": "vjepa2_base",
        "folder": "vjepa2_base",
        "name": "V-JEPA 2.1 Base",
        "architecture": "V-JEPA 2.1 ViT-B/16 (VARS Attention Fusion)",
        "frames": 16,
    },
    {
        "id": "videomae_base",
        "folder": "videomae_base",
        "name": "VideoMAE Base",
        "architecture": "VideoMAE-B/16 (VARS Attention Fusion)",
        "frames": 16,
    },
    {
        "id": "slowfast_r50",
        "folder": "slowfast_r50",
        "name": "SlowFast-R50",
        "architecture": "SlowFast ResNet-50 (Dual-Pathway Max Fusion)",
        "frames": 32,
    },
    {
        "id": "tc_clip",
        "folder": "tc_clip",
        "name": "TC-CLIP",
        "architecture": "TC-CLIP ViT-B/16 (Temporal Contextualization + Max Fusion)",
        "frames": 16,
    },
    {
        "id": "r3d_18",
        "folder": "r3d_18",
        "name": "R3D-18",
        "architecture": "3D ResNet-18 (Spatiotemporal Conv + Max Fusion · Stats Only)",
        "frames": 16,
    },
    {
        "id": "r2plus1d_18",
        "folder": "r2plus1d_18",
        "name": "R(2+1)D-18",
        "architecture": "Factorized (2+1)D ResNet-18 (Max Fusion · Stats Only)",
        "frames": 16,
    },
]


def _parse_classification_report_section(lines: List[str]) -> Dict[str, Any]:
    classes: List[Dict[str, Any]] = []
    macro_avg: Optional[Dict[str, Any]] = None
    weighted_avg: Optional[Dict[str, Any]] = None
    accuracy: Optional[float] = None
    total_support: Optional[int] = None

    row_pattern = re.compile(
        r"^\s*(.+?)\s+([0-9]+\.[0-9]+)\s+([0-9]+\.[0-9]+)\s+([0-9]+\.[0-9]+)\s+([0-9]+)\s*$"
    )
    acc_pattern = re.compile(r"^\s*accuracy\s+([0-9]+\.[0-9]+)\s+([0-9]+)\s*$")

    for line in lines:
        acc_match = acc_pattern.match(line)
        if acc_match:
            accuracy = float(acc_match.group(1))
            total_support = int(acc_match.group(2))
            continue

        row_match = row_pattern.match(line)
        if not row_match:
            continue

        label = row_match.group(1).strip()
        entry = {
            "label": label,
            "precision": float(row_match.group(2)),
            "recall": float(row_match.group(3)),
            "f1_score": float(row_match.group(4)),
            "support": int(row_match.group(5)),
        }
        if label == "macro avg":
            macro_avg = entry
        elif label == "weighted avg":
            weighted_avg = entry
        else:
            classes.append(entry)

    return {
        "classes": classes,
        "accuracy": accuracy,
        "total_support": total_support,
        "macro_avg": macro_avg,
        "weighted_avg": weighted_avg,
    }


def parse_classification_report(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"action": None, "severity": None, "raw": ""}

    raw_text = path.read_text(encoding="utf-8")
    action_lines: List[str] = []
    severity_lines: List[str] = []
    section: Optional[str] = None

    for line in raw_text.splitlines():
        if "--- ACTION CLASSIFICATION ---" in line:
            section = "action"
            continue
        if "--- SEVERITY CLASSIFICATION ---" in line:
            section = "severity"
            continue
        if section == "action":
            action_lines.append(line)
        elif section == "severity":
            severity_lines.append(line)

    return {
        "action": _parse_classification_report_section(action_lines) if action_lines else None,
        "severity": _parse_classification_report_section(severity_lines) if severity_lines else None,
        "raw": raw_text,
    }


def read_history_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if v is None or v == "":
                    continue
                if k == "epoch":
                    parsed[k] = int(float(v))
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def read_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _summarize_history(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not history:
        return {}

    best_by_score = max(history, key=lambda r: r.get("valid_score", 0.0))
    valid_losses = [r for r in history if "valid_loss" in r]
    train_losses = [r for r in history if "train_loss" in r]
    best_by_loss = min(valid_losses, key=lambda r: r["valid_loss"]) if valid_losses else None

    best_action_vals = [r["valid_action_acc"] for r in history if "valid_action_acc" in r]
    best_severity_vals = [r["valid_severity_acc"] for r in history if "valid_severity_acc" in r]

    return {
        "total_epochs": len(history),
        "best_epoch": best_by_score["epoch"],
        "best_valid_score": best_by_score.get("valid_score"),
        "best_valid_action_acc": max(best_action_vals) if best_action_vals else None,
        "best_valid_action_bal_acc": max(
            (r["valid_action_bal_acc"] for r in history if "valid_action_bal_acc" in r),
            default=None,
        ),
        "best_valid_severity_acc": max(best_severity_vals) if best_severity_vals else None,
        "best_valid_severity_bal_acc": max(
            (r["valid_severity_bal_acc"] for r in history if "valid_severity_bal_acc" in r),
            default=None,
        ),
        "min_valid_loss": best_by_loss["valid_loss"] if best_by_loss else None,
        "min_valid_loss_epoch": best_by_loss["epoch"] if best_by_loss else None,
        "initial_train_loss": train_losses[0]["train_loss"] if train_losses else None,
        "final_train_loss": train_losses[-1]["train_loss"] if train_losses else None,
        "initial_valid_loss": valid_losses[0]["valid_loss"] if valid_losses else None,
        "final_valid_loss": valid_losses[-1]["valid_loss"] if valid_losses else None,
    }


def _collect_graphs(model_folder: str) -> Dict[str, Optional[str]]:
    graphs_dir = OUTPUTS_DIR / model_folder / "graphs"
    result: Dict[str, Optional[str]] = {}
    for key, filename in [
        ("training_curves", "training_curves.png"),
        ("cm_action", "cm_action.png"),
        ("cm_severity", "cm_severity.png"),
    ]:
        candidate = graphs_dir / filename
        result[key] = f"/outputs/{model_folder}/graphs/{filename}" if candidate.is_file() else None
    return result


def _find_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    for name in ("best_model.pt", "best_model.pth.tar", "best_model.pth"):
        candidate = ckpt_dir / name
        if candidate.is_file():
            return candidate
    return None


def get_model_analytics(model_id: str, folder: str, display_name: str, architecture: str, frames: int) -> Dict[str, Any]:
    model_dir = OUTPUTS_DIR / folder
    history = read_history_csv(model_dir / "history.csv")
    test_metrics = read_json_file(model_dir / "test_metrics.json") or {}
    report = parse_classification_report(model_dir / "metrics" / "classification_report.txt")
    summary = _summarize_history(history)
    best_ckpt = _find_checkpoint(model_dir / "checkpoints")

    action_macro = (report.get("action") or {}).get("macro_avg") or {}
    action_weighted = (report.get("action") or {}).get("weighted_avg") or {}
    severity_macro = (report.get("severity") or {}).get("macro_avg") or {}
    severity_weighted = (report.get("severity") or {}).get("weighted_avg") or {}

    combined_bal = test_metrics.get("combined_balanced_accuracy")
    if combined_bal is None and "action_balanced_accuracy" in test_metrics and "severity_balanced_accuracy" in test_metrics:
        combined_bal = (test_metrics["action_balanced_accuracy"] + test_metrics["severity_balanced_accuracy"]) / 2.0

    return {
        "id": model_id,
        "folder": folder,
        "name": display_name,
        "architecture": architecture,
        "frames": frames,
        "image_size": 224,
        "views": 2,
        "checkpoint_exists": best_ckpt is not None,
        "checkpoint_size_mb": round(best_ckpt.stat().st_size / (1024 * 1024), 1) if best_ckpt else None,
        "test_metrics": test_metrics,
        "combined_balanced_accuracy": combined_bal,
        "classification_summary": {
            "test_samples": (report.get("action") or {}).get("total_support") or 251,
            "action_macro_precision": action_macro.get("precision"),
            "action_macro_recall": action_macro.get("recall"),
            "action_macro_f1": action_macro.get("f1_score") or test_metrics.get("action_f1_macro"),
            "action_weighted_precision": action_weighted.get("precision"),
            "action_weighted_recall": action_weighted.get("recall"),
            "action_weighted_f1": action_weighted.get("f1_score"),
            "severity_macro_precision": severity_macro.get("precision"),
            "severity_macro_recall": severity_macro.get("recall"),
            "severity_macro_f1": severity_macro.get("f1_score") or test_metrics.get("severity_f1_macro"),
            "severity_weighted_precision": severity_weighted.get("precision"),
            "severity_weighted_recall": severity_weighted.get("recall"),
            "severity_weighted_f1": severity_weighted.get("f1_score"),
        },
        "classification_report": report,
        "training_summary": summary,
        "history": history,
        "graphs": _collect_graphs(folder),
    }


def compute_dynamic_comparison(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compare all available models dynamically from observed test metrics and training curves."""
    metric_specs = [
        ("action_accuracy", "Action Accuracy", lambda m: m["test_metrics"].get("action_accuracy"), True, "test_metrics.json"),
        ("action_balanced_accuracy", "Action Balanced Accuracy", lambda m: m["test_metrics"].get("action_balanced_accuracy"), True, "test_metrics.json"),
        ("severity_accuracy", "Severity Accuracy", lambda m: m["test_metrics"].get("severity_accuracy"), True, "test_metrics.json"),
        ("severity_balanced_accuracy", "Severity Balanced Accuracy", lambda m: m["test_metrics"].get("severity_balanced_accuracy"), True, "test_metrics.json"),
        ("combined_balanced_accuracy", "Combined Balanced Accuracy", lambda m: m.get("combined_balanced_accuracy"), True, "test_metrics.json"),
        ("action_f1_macro", "Action Macro F1-Score", lambda m: m["test_metrics"].get("action_f1_macro"), True, "test_metrics.json"),
        ("severity_f1_macro", "Severity Macro F1-Score", lambda m: m["test_metrics"].get("severity_f1_macro"), True, "test_metrics.json"),
        ("min_valid_loss", "Minimum Validation Loss", lambda m: m["training_summary"].get("min_valid_loss"), False, "history.csv"),
    ]

    win_counts: Dict[str, int] = {mid: 0 for mid in models}
    comparisons: List[Dict[str, Any]] = []

    for key, label, getter, higher_is_better, source in metric_specs:
        values: Dict[str, Optional[float]] = {mid: getter(m) for mid, m in models.items()}
        available = {mid: val for mid, val in values.items() if val is not None}
        if len(available) < 2:
            continue

        best_mid = (
            max(available, key=lambda k: available[k])
            if higher_is_better
            else min(available, key=lambda k: available[k])
        )
        win_counts[best_mid] = win_counts.get(best_mid, 0) + 1

        comparisons.append({
            "key": key,
            "label": label,
            "values": values,
            "higher_is_better": higher_is_better,
            "winner": best_mid,
            "winner_name": models[best_mid]["name"],
            "source": source,
        })

    overall_winner = max(win_counts, key=lambda k: win_counts[k]) if win_counts else None
    overall_winner_name = models[overall_winner]["name"] if overall_winner else "N/A"

    insights: List[str] = []
    # Rank by combined balanced accuracy
    ranked_comb = sorted(
        [(mid, m["combined_balanced_accuracy"]) for mid, m in models.items() if m.get("combined_balanced_accuracy") is not None],
        key=lambda x: x[1],
        reverse=True,
    )
    if len(ranked_comb) >= 2:
        top_id, top_val = ranked_comb[0]
        runner_id, runner_val = ranked_comb[1]
        insights.append(
            f"{models[top_id]['name']} leads overall with {top_val * 100:.2f}% Combined Balanced Accuracy (+{(top_val - runner_val) * 100:.2f} pp ahead of {models[runner_id]['name']} at {runner_val * 100:.2f}%)."
        )

    ranked_act = sorted(
        [(mid, m["test_metrics"].get("action_accuracy")) for mid, m in models.items() if m["test_metrics"].get("action_accuracy") is not None],
        key=lambda x: x[1],
        reverse=True,
    )
    if len(ranked_act) >= 2:
        insights.append(
            f"For 8-class foul action classification, {models[ranked_act[0][0]]['name']} reaches {ranked_act[0][1] * 100:.2f}% accuracy and {models[ranked_act[0][0]]['test_metrics'].get('action_balanced_accuracy', 0) * 100:.2f}% balanced accuracy."
        )

    ranked_sev = sorted(
        [(mid, m["test_metrics"].get("severity_accuracy")) for mid, m in models.items() if m["test_metrics"].get("severity_accuracy") is not None],
        key=lambda x: x[1],
        reverse=True,
    )
    if len(ranked_sev) >= 2:
        insights.append(
            f"For referee severity prediction, {models[ranked_sev[0][0]]['name']} achieves the highest accuracy ({ranked_sev[0][1] * 100:.2f}%), followed by {models[ranked_sev[1][0]]['name']} ({ranked_sev[1][1] * 100:.2f}%)."
        )

    ranked_loss = sorted(
        [(mid, m["training_summary"].get("min_valid_loss")) for mid, m in models.items() if m["training_summary"].get("min_valid_loss") is not None],
        key=lambda x: x[1],
    )
    if ranked_loss:
        insights.append(
            f"Among models logging cross-entropy loss, {models[ranked_loss[0][0]]['name']} reaches the lowest validation loss ({ranked_loss[0][1]:.4f})."
        )

    return {
        "overall_winner": overall_winner,
        "overall_winner_name": overall_winner_name,
        "win_counts": win_counts,
        "total_compared": len(comparisons),
        "metric_breakdown": comparisons,
        "insights": insights,
    }


def get_all_metrics_payload() -> Dict[str, Any]:
    models: Dict[str, Dict[str, Any]] = {}
    for entry in MODEL_CATALOG:
        model_dir = OUTPUTS_DIR / entry["folder"]
        if model_dir.is_dir():
            models[entry["id"]] = get_model_analytics(
                model_id=entry["id"],
                folder=entry["folder"],
                display_name=entry["name"],
                architecture=entry["architecture"],
                frames=entry["frames"],
            )

    comparison_table = []
    for mid, m in models.items():
        tm = m["test_metrics"]
        comparison_table.append({
            "id": mid,
            "Model": m["name"],
            "Action_Acc": tm.get("action_accuracy"),
            "Action_Bal_Acc": tm.get("action_balanced_accuracy"),
            "Action_Macro_F1": tm.get("action_f1_macro"),
            "Severity_Acc": tm.get("severity_accuracy"),
            "Severity_Bal_Acc": tm.get("severity_balanced_accuracy"),
            "Severity_Macro_F1": tm.get("severity_f1_macro"),
            "Combined_Bal_Acc": m.get("combined_balanced_accuracy"),
        })

    dynamic_summary = compute_dynamic_comparison(models)

    comp_graphs = {}
    for key, filename in [
        ("learning_curves_comparison", "learning_curves_comparison.png"),
        ("test_metrics_bar_comparison", "test_metrics_bar_comparison.png"),
        ("cm_mvit_action", "cm_mvit_action.png"),
        ("cm_mvit_severity", "cm_mvit_severity.png"),
        ("cm_uniformer_action", "cm_uniformer_action.png"),
        ("cm_uniformer_severity", "cm_uniformer_severity.png"),
    ]:
        p = OUTPUTS_DIR / "comparison" / filename
        comp_graphs[key] = f"/outputs/comparison/{filename}" if p.is_file() else None

    return {
        "model_order": list(models.keys()),
        "models": models,
        "comparison_table": comparison_table,
        "comparison_summary": dynamic_summary,
        "comparison_graphs": comp_graphs,
        "dataset_info": {
            "name": "SoccerNet-MVFoul",
            "test_samples": 251,
            "num_action_classes": 8,
            "num_severity_classes": 4,
            "views_per_sample": 2,
        },
    }
