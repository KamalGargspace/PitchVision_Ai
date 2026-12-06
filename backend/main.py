"""FastAPI backend for PITCHVISION AI."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from history_store import PredictionHistoryStore
from metrics_service import OUTPUTS_DIR, get_all_metrics_payload
from model_service import MODEL_SPECS, VIDEO_EXTENSIONS, ModelInferenceService

inference_service = ModelInferenceService()
history_store = PredictionHistoryStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload both checkpoints once at startup so inference requests do not reload weights
    try:
        await run_in_threadpool(inference_service.load_all_models)
    except Exception as exc:
        print(f"[PITCHVISION AI] Model preload warning: {exc}")
    yield


app = FastAPI(
    title="PITCHVISION AI API",
    description="Intelligent Football Foul Detection & VAR Analysis API powered by MViT-v2-S and UniFormerV2-B16",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if OUTPUTS_DIR.is_dir():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _validate_upload_extension(upload: UploadFile) -> str:
    filename = upload.filename or "upload.mp4"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext or 'unknown'}'. Supported formats: {', '.join(VIDEO_EXTENSIONS)}",
        )
    return ext


async def _save_temp_video(upload: UploadFile) -> str:
    ext = _validate_upload_extension(upload)
    content = await upload.read()
    if not content:
        raise HTTPException(status_code=400, detail=f"Uploaded video '{upload.filename}' is empty.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        tmp.write(content)
        tmp.flush()
    finally:
        tmp.close()
    return tmp.name


def _cleanup_paths(paths: List[str]) -> None:
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.unlink(p)
        except OSError:
            pass


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    status = inference_service.get_status()
    loaded_count = sum(1 for m in status["models"].values() if m.get("loaded"))
    return {
        "status": "ok" if loaded_count > 0 else "degraded",
        "backend": "online",
        "device": status["device"],
        "models_loaded": loaded_count,
        "total_models": len(MODEL_SPECS),
        "models": {
            mid: {
                "name": info["name"],
                "loaded": info["loaded"],
                "error": info.get("error"),
            }
            for mid, info in status["models"].items()
        },
    }


@app.get("/api/models")
async def list_models() -> Dict[str, Any]:
    return inference_service.get_status()


@app.get("/api/metrics")
async def get_metrics() -> Dict[str, Any]:
    payload = get_all_metrics_payload()
    status = inference_service.get_status()
    for mid, model_info in payload["models"].items():
        runtime = status["models"].get(mid, {})
        model_info["runtime"] = {
            "loaded": runtime.get("loaded", False),
            "device": runtime.get("device"),
            "parameters": runtime.get("parameters"),
            "checkpoint_epoch": runtime.get("checkpoint_epoch"),
            "checkpoint_score": runtime.get("checkpoint_score"),
        }
    return payload


@app.get("/api/training-history")
async def get_training_history() -> Dict[str, Any]:
    payload = get_all_metrics_payload()
    return {
        mid: {
            "id": data["id"],
            "name": data["name"],
            "architecture": data["architecture"],
            "frames": data["frames"],
            "training_summary": data["training_summary"],
            "history": data["history"],
            "graphs": data["graphs"],
            "checkpoint_size_mb": data["checkpoint_size_mb"],
        }
        for mid, data in payload["models"].items()
    }


def _collect_uploads(
    videos: Optional[List[UploadFile]],
    video: Optional[UploadFile],
    secondary_video: Optional[UploadFile],
) -> List[UploadFile]:
    uploads: List[UploadFile] = []
    if videos:
        uploads.extend([u for u in videos if u is not None and u.filename])
    if video is not None and video.filename:
        uploads.append(video)
    if secondary_video is not None and secondary_video.filename:
        uploads.append(secondary_video)
    if not uploads:
        raise HTTPException(status_code=400, detail="Please upload at least 1 video clip.")
    if len(uploads) > 4:
        raise HTTPException(status_code=400, detail="Maximum 4 camera angle clips can be uploaded per analysis.")
    return uploads


@app.post("/api/predict")
async def predict_foul(
    videos: Optional[List[UploadFile]] = File(None),
    video: Optional[UploadFile] = File(None),
    secondary_video: Optional[UploadFile] = File(None),
    model: str = Form("mvit_v2_s"),
) -> Dict[str, Any]:
    if model not in MODEL_SPECS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model}'. Valid options: {', '.join(MODEL_SPECS.keys())}",
        )

    uploads = _collect_uploads(videos, video, secondary_video)
    filenames = [u.filename or f"angle_{i+1}.mp4" for i, u in enumerate(uploads)]
    temp_paths: List[str] = []

    try:
        for upload in uploads:
            temp_paths.append(await _save_temp_video(upload))

        result = await run_in_threadpool(inference_service.predict_single, model, temp_paths)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        _cleanup_paths(temp_paths)

    history_entry = history_store.add_entry(
        {
            "filename": filenames[0],
            "secondary_filename": ", ".join(filenames[1:]) if len(filenames) > 1 else None,
            "filenames": filenames,
            "views_used": len(filenames),
            "mode": "single",
            "model_selection": model,
            "model_label": result["model_name"],
            "predicted_action": result["action"]["predicted_class"],
            "action_confidence": result["action"]["confidence"],
            "predicted_severity": result["severity"]["predicted_class"],
            "severity_confidence": result["severity"]["confidence"],
            "offence_status": result["severity"]["offence_status"],
            "card_decision": result["severity"]["card_decision"],
            "inference_time_ms": result["inference_time_ms"],
            "status": "completed",
            "result": result,
        }
    )

    return {
        "history_id": history_entry["id"],
        "created_at": history_entry["created_at"],
        "filename": history_entry["filename"],
        "secondary_filename": history_entry["secondary_filename"],
        "filenames": filenames,
        "views_used": len(filenames),
        "mode": "single",
        "prediction": result,
    }


@app.post("/api/compare")
async def compare_models_on_video(
    videos: Optional[List[UploadFile]] = File(None),
    video: Optional[UploadFile] = File(None),
    secondary_video: Optional[UploadFile] = File(None),
    models: Optional[str] = Form(None),
) -> Dict[str, Any]:
    uploads = _collect_uploads(videos, video, secondary_video)
    filenames = [u.filename or f"angle_{i+1}.mp4" for i, u in enumerate(uploads)]
    temp_paths: List[str] = []

    if models:
        selected_models = [m.strip() for m in models.split(",") if m.strip() in MODEL_SPECS]
        if len(selected_models) < 2:
            raise HTTPException(status_code=400, detail="Select at least 2 valid models to compare.")
    else:
        selected_models = list(MODEL_SPECS.keys())

    try:
        for upload in uploads:
            temp_paths.append(await _save_temp_video(upload))

        results: Dict[str, Any] = {}
        for mid in selected_models:
            results[mid] = await run_in_threadpool(inference_service.predict_single, mid, temp_paths)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison inference failed: {exc}") from exc
    finally:
        _cleanup_paths(temp_paths)

    action_preds = [r["action"]["predicted_class"] for r in results.values()]
    severity_preds = [r["severity"]["predicted_class"] for r in results.values()]
    action_agreement = len(set(action_preds)) == 1
    severity_agreement = len(set(severity_preds)) == 1

    # Majority / highest-confidence consensus
    best_action_res = max(results.values(), key=lambda r: r["action"]["confidence"])
    best_severity_res = max(results.values(), key=lambda r: r["severity"]["confidence"])
    faster_model = min(results.keys(), key=lambda mid: results[mid]["inference_time_ms"])

    if action_agreement:
        agree_summary = f"Across {len(filenames)} angle(s), all {len(selected_models)} models agree on '{action_preds[0]}'."
    else:
        parts = [f"{r['model_name']}: {r['action']['predicted_class']} ({r['action']['confidence']*100:.0f}%)" for r in results.values()]
        agree_summary = f"Across {len(filenames)} angle(s), models split: " + " | ".join(parts)

    comparison_payload = {
        "results": results,
        "agreement": {
            "action_match": action_agreement,
            "severity_match": severity_agreement,
            "faster_model": faster_model,
            "summary": agree_summary,
        },
    }

    total_ms = round(sum(r["inference_time_ms"] for r in results.values()), 1)
    history_entry = history_store.add_entry(
        {
            "filename": filenames[0],
            "secondary_filename": ", ".join(filenames[1:]) if len(filenames) > 1 else None,
            "filenames": filenames,
            "views_used": len(filenames),
            "mode": "compare",
            "model_selection": "compare",
            "model_label": f"Compare {len(selected_models)} Models",
            "predicted_action": best_action_res["action"]["predicted_class"],
            "action_confidence": best_action_res["action"]["confidence"],
            "predicted_severity": best_severity_res["severity"]["predicted_class"],
            "severity_confidence": best_severity_res["severity"]["confidence"],
            "offence_status": best_severity_res["severity"]["offence_status"],
            "card_decision": best_severity_res["severity"]["card_decision"],
            "inference_time_ms": total_ms,
            "status": "completed",
            "result": comparison_payload,
        }
    )

    return {
        "history_id": history_entry["id"],
        "created_at": history_entry["created_at"],
        "filename": history_entry["filename"],
        "secondary_filename": history_entry["secondary_filename"],
        "filenames": filenames,
        "views_used": len(filenames),
        "mode": "compare",
        **comparison_payload,
    }


@app.get("/api/predictions")
async def list_predictions(
    model: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
) -> Dict[str, Any]:
    entries = history_store.list_entries(model_filter=model, search=search)
    return {"items": entries, "total": len(entries)}


@app.get("/api/predictions/{entry_id}")
async def get_prediction(entry_id: str) -> Dict[str, Any]:
    entry = history_store.get_entry(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Prediction entry not found.")
    return entry


@app.delete("/api/predictions/{entry_id}")
async def delete_prediction(entry_id: str) -> Dict[str, Any]:
    deleted = history_store.delete_entry(entry_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Prediction entry not found.")
    return {"deleted": True, "id": entry_id}
