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
) -> Dict[str, Any]:
    uploads = _collect_uploads(videos, video, secondary_video)
    filenames = [u.filename or f"angle_{i+1}.mp4" for i, u in enumerate(uploads)]
    temp_paths: List[str] = []

    try:
        for upload in uploads:
            temp_paths.append(await _save_temp_video(upload))

        mvit_res = await run_in_threadpool(inference_service.predict_single, "mvit_v2_s", temp_paths)
        unif_res = await run_in_threadpool(inference_service.predict_single, "uniformerv2_b16", temp_paths)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Comparison inference failed: {exc}") from exc
    finally:
        _cleanup_paths(temp_paths)

    action_agreement = mvit_res["action"]["predicted_class"] == unif_res["action"]["predicted_class"]
    severity_agreement = mvit_res["severity"]["predicted_class"] == unif_res["severity"]["predicted_class"]

    comparison_payload = {
        "mvit_v2_s": mvit_res,
        "uniformerv2_b16": unif_res,
        "agreement": {
            "action_match": action_agreement,
            "severity_match": severity_agreement,
            "faster_model": (
                "mvit_v2_s"
                if mvit_res["inference_time_ms"] <= unif_res["inference_time_ms"]
                else "uniformerv2_b16"
            ),
            "summary": (
                f"Across {len(filenames)} angle(s), both models agree on action ('{mvit_res['action']['predicted_class']}')"
                if action_agreement
                else f"Across {len(filenames)} angle(s), models diverge: MViT-v2-S predicts '{mvit_res['action']['predicted_class']}' ({mvit_res['action']['confidence']*100:.1f}%) while UniFormerV2-B16 predicts '{unif_res['action']['predicted_class']}' ({unif_res['action']['confidence']*100:.1f}%)."
            ),
        },
    }

    history_entry = history_store.add_entry(
        {
            "filename": filenames[0],
            "secondary_filename": ", ".join(filenames[1:]) if len(filenames) > 1 else None,
            "filenames": filenames,
            "views_used": len(filenames),
            "mode": "compare",
            "model_selection": "compare",
            "model_label": "MViT-v2-S vs UniFormerV2-B16",
            "predicted_action": mvit_res["action"]["predicted_class"],
            "action_confidence": mvit_res["action"]["confidence"],
            "predicted_severity": mvit_res["severity"]["predicted_class"],
            "severity_confidence": mvit_res["severity"]["confidence"],
            "offence_status": mvit_res["severity"]["offence_status"],
            "card_decision": mvit_res["severity"]["card_decision"],
            "inference_time_ms": round(mvit_res["inference_time_ms"] + unif_res["inference_time_ms"], 1),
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
