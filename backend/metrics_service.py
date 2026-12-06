"""Parse and serve actual training history, test metrics, classification reports, and dynamic model comparison."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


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
    best_by_loss = min(history, key=lambda r: r.get("valid_loss", float("inf")))
    best_action = max(history, key=lambda r: r.get("valid_action_acc", 0.0))
    best_severity = max(history, key=lambda r: r.get("valid_severity_acc", 0.0))
    last = history[-1]
    first = history[0]

    return {
        "total_epochs": len(history),
        "best_epoch": best_by_score["epoch"],
        "best_valid_score": best_by_score["valid_score"],
        "best_valid_action_acc": best_action["valid_action_acc"],
        "best_valid_action_bal_acc": max(r["valid_action_bal_acc"] for r in history),
        "best_valid_severity_acc": best_severity["valid_severity_acc"],
        "best_valid_severity_bal_acc": max(r["valid_severity_bal_acc"] for r in history),
        "min_valid_loss": best_by_loss["valid_loss"],
        "min_valid_loss_epoch": best_by_loss["epoch"],
        "initial_train_loss": first["train_loss"],
        "final_train_loss": last["train_loss"],
        "initial_valid_loss": first["valid_loss"],
        "final_valid_loss": last["valid_loss"],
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


def get_model_analytics(model_id: str, folder: str, display_name: str, architecture: str, frames: int) -> Dict[str, Any]:
    model_dir = OUTPUTS_DIR / folder
    history = read_history_csv(model_dir / "history.csv")
    test_metrics = read_json_file(model_dir / "test_metrics.json") or {}
    report = parse_classification_report(model_dir / "metrics" / "classification_report.txt")
    summary = _summarize_history(history)
    best_ckpt = model_dir / "checkpoints" / "best_model.pt"
    last_ckpt = model_dir / "checkpoints" / "last_model.pt"

    action_macro = (report.get("action") or {}).get("macro_avg") or {}
    action_weighted = (report.get("action") or {}).get("weighted_avg") or {}
    severity_macro = (report.get("severity") or {}).get("macro_avg") or {}
    severity_weighted = (report.get("severity") or {}).get("weighted_avg") or {}

    return {
        "id": model_id,
        "folder": folder,
        "name": display_name,
        "architecture": architecture,
        "frames": frames,
        "image_size": 224,
        "views": 2,
        "checkpoint_exists": best_ckpt.is_file(),
        "checkpoint_size_mb": round(best_ckpt.stat().st_size / (1024 * 1024), 1) if best_ckpt.is_file() else None,
        "last_checkpoint_size_mb": round(last_ckpt.stat().st_size / (1024 * 1024), 1) if last_ckpt.is_file() else None,
        "test_metrics": test_metrics,
        "combined_balanced_accuracy": (
            (test_metrics.get("action_balanced_accuracy", 0.0) + test_metrics.get("severity_balanced_accuracy", 0.0)) / 2.0
            if test_metrics
            else None
        ),
        "classification_summary": {
            "test_samples": (report.get("action") or {}).get("total_support"),
            "action_macro_precision": action_macro.get("precision"),
            "action_macro_recall": action_macro.get("recall"),
            "action_macro_f1": action_macro.get("f1_score"),
            "action_weighted_precision": action_weighted.get("precision"),
            "action_weighted_recall": action_weighted.get("recall"),
            "action_weighted_f1": action_weighted.get("f1_score"),
            "severity_macro_precision": severity_macro.get("precision"),
            "severity_macro_recall": severity_macro.get("recall"),
            "severity_macro_f1": severity_macro.get("f1_score"),
            "severity_weighted_precision": severity_weighted.get("precision"),
            "severity_weighted_recall": severity_weighted.get("recall"),
            "severity_weighted_f1": severity_weighted.get("f1_score"),
        },
        "classification_report": report,
        "training_summary": summary,
        "history": history,
        "graphs": _collect_graphs(folder),
    }


def compute_dynamic_comparison(mvit: Dict[str, Any], uniformer: Dict[str, Any]) -> Dict[str, Any]:
    """Compute metric-by-metric winners directly from observed test metrics and training curves."""
    m_tm = mvit["test_metrics"]
    u_tm = uniformer["test_metrics"]
    m_cs = mvit["classification_summary"]
    u_cs = uniformer["classification_summary"]
    m_ts = mvit["training_summary"]
    u_ts = uniformer["training_summary"]

    metric_specs = [
        ("action_accuracy", "Action Accuracy", m_tm.get("action_accuracy"), u_tm.get("action_accuracy"), True, "test_metrics.json"),
        ("action_balanced_accuracy", "Action Balanced Accuracy", m_tm.get("action_balanced_accuracy"), u_tm.get("action_balanced_accuracy"), True, "test_metrics.json"),
        ("action_f1_macro", "Action Macro F1-Score", m_tm.get("action_f1_macro"), u_tm.get("action_f1_macro"), True, "test_metrics.json"),
        ("action_macro_precision", "Action Macro Precision", m_cs.get("action_macro_precision"), u_cs.get("action_macro_precision"), True, "classification_report.txt"),
        ("action_macro_recall", "Action Macro Recall", m_cs.get("action_macro_recall"), u_cs.get("action_macro_recall"), True, "classification_report.txt"),
        ("severity_accuracy", "Severity Accuracy", m_tm.get("severity_accuracy"), u_tm.get("severity_accuracy"), True, "test_metrics.json"),
        ("severity_balanced_accuracy", "Severity Balanced Accuracy", m_tm.get("severity_balanced_accuracy"), u_tm.get("severity_balanced_accuracy"), True, "test_metrics.json"),
        ("severity_f1_macro", "Severity Macro F1-Score", m_tm.get("severity_f1_macro"), u_tm.get("severity_f1_macro"), True, "test_metrics.json"),
        ("severity_macro_precision", "Severity Macro Precision", m_cs.get("severity_macro_precision"), u_cs.get("severity_macro_precision"), True, "classification_report.txt"),
        ("severity_macro_recall", "Severity Macro Recall", m_cs.get("severity_macro_recall"), u_cs.get("severity_macro_recall"), True, "classification_report.txt"),
        ("combined_balanced_accuracy", "Combined Balanced Accuracy", mvit.get("combined_balanced_accuracy"), uniformer.get("combined_balanced_accuracy"), True, "model_comparison.json"),
        ("min_valid_loss", "Minimum Validation Loss", m_ts.get("min_valid_loss"), u_ts.get("min_valid_loss"), False, "history.csv"),
    ]

    comparisons: List[Dict[str, Any]] = []
    mvit_wins = 0
    uniformer_wins = 0
    ties = 0

    for key, label, m_val, u_val, higher_is_better, source in metric_specs:
        if m_val is None or u_val is None:
            continue
        if abs(m_val - u_val) < 1e-9:
            winner = "tie"
            ties += 1
        elif (m_val > u_val) if higher_is_better else (m_val < u_val):
            winner = "mvit_v2_s"
            mvit_wins += 1
        else:
            winner = "uniformerv2_b16"
            uniformer_wins += 1

        comparisons.append({
            "key": key,
            "label": label,
            "mvit_v2_s": m_val,
            "uniformerv2_b16": u_val,
            "delta": m_val - u_val,
            "higher_is_better": higher_is_better,
            "winner": winner,
            "source": source,
        })

    if mvit_wins > uniformer_wins:
        overall_winner = "mvit_v2_s"
        overall_winner_name = mvit["name"]
    elif uniformer_wins > mvit_wins:
        overall_winner = "uniformerv2_b16"
        overall_winner_name = uniformer["name"]
    else:
        overall_winner = "tie"
        overall_winner_name = "Tie"

    # Derive factual insights from actual metrics
    insights: List[str] = []
    m_comb = mvit.get("combined_balanced_accuracy") or 0.0
    u_comb = uniformer.get("combined_balanced_accuracy") or 0.0
    if m_comb != u_comb:
        lead_name = mvit["name"] if m_comb > u_comb else uniformer["name"]
        trail_name = uniformer["name"] if m_comb > u_comb else mvit["name"]
        diff_pp = abs(m_comb - u_comb) * 100.0
        insights.append(
            f"{lead_name} leads in Combined Balanced Accuracy ({max(m_comb, u_comb)*100:.2f}% vs {min(m_comb, u_comb)*100:.2f}%, +{diff_pp:.2f} pp over {trail_name})."
        )

    m_act_f1 = m_tm.get("action_f1_macro", 0.0)
    u_act_f1 = u_tm.get("action_f1_macro", 0.0)
    if m_act_f1 != u_act_f1:
        lead_name = mvit["name"] if m_act_f1 > u_act_f1 else uniformer["name"]
        insights.append(
            f"For multi-class foul action recognition, {lead_name} achieves a Macro F1 of {max(m_act_f1, u_act_f1)*100:.2f}% vs {min(m_act_f1, u_act_f1)*100:.2f}%, showing stronger discrimination across minority foul categories."
        )

    m_sev_acc = m_tm.get("severity_accuracy", 0.0)
    u_sev_acc = u_tm.get("severity_accuracy", 0.0)
    m_sev_bal = m_tm.get("severity_balanced_accuracy", 0.0)
    u_sev_bal = u_tm.get("severity_balanced_accuracy", 0.0)
    if u_sev_acc > m_sev_acc and m_sev_bal > u_sev_bal:
        insights.append(
            f"{uniformer['name']} records higher raw Severity Accuracy ({u_sev_acc*100:.2f}% vs {m_sev_acc*100:.2f}%), whereas {mvit['name']} achieves higher Severity Balanced Accuracy ({m_sev_bal*100:.2f}% vs {u_sev_bal*100:.2f}%) and Severity Macro F1 ({m_tm.get('severity_f1_macro', 0)*100:.2f}% vs {u_tm.get('severity_f1_macro', 0)*100:.2f}%) due to predicting beyond the dominant 'Offence + No card' class."
        )

    m_loss = m_ts.get("min_valid_loss")
    u_loss = u_ts.get("min_valid_loss")
    if m_loss is not None and u_loss is not None:
        loss_leader = mvit["name"] if m_loss < u_loss else uniformer["name"]
        insights.append(
            f"{loss_leader} converges to a lower validation loss ({min(m_loss, u_loss):.4f} vs {max(m_loss, u_loss):.4f})."
        )

    return {
        "overall_winner": overall_winner,
        "overall_winner_name": overall_winner_name,
        "mvit_wins": mvit_wins,
        "uniformer_wins": uniformer_wins,
        "ties": ties,
        "total_compared": len(comparisons),
        "metric_breakdown": comparisons,
        "insights": insights,
    }


def get_all_metrics_payload() -> Dict[str, Any]:
    mvit = get_model_analytics(
        model_id="mvit_v2_s",
        folder="mvit_v2_s",
        display_name="MViT-v2-S",
        architecture="Multiscale Vision Transformer (MViT-v2-S Multi-Task)",
        frames=16,
    )
    uniformer = get_model_analytics(
        model_id="uniformerv2_b16",
        folder="uniformerv2_b16",
        display_name="UniFormerV2-B16",
        architecture="UniFormerV2-B/16 (CLIP-Pretrained Multi-Task)",
        frames=8,
    )
    comparison_table = read_json_file(OUTPUTS_DIR / "comparison" / "model_comparison.json") or []
    dynamic_summary = compute_dynamic_comparison(mvit, uniformer)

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
        "models": {
            "mvit_v2_s": mvit,
            "uniformerv2_b16": uniformer,
        },
        "comparison_table": comparison_table,
        "comparison_summary": dynamic_summary,
        "comparison_graphs": comp_graphs,
        "dataset_info": {
            "name": "SoccerNet-MVFoul",
            "test_samples": mvit["classification_summary"]["test_samples"],
            "num_action_classes": 8,
            "num_severity_classes": 4,
            "views_per_sample": 2,
        },
    }
