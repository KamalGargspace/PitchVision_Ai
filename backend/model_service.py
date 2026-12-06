"""Inference service for MViT-v2-S and UniFormerV2-B16 trained multi-task checkpoints."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
EXTERNAL_UNIFORMER_DIR = PROJECT_ROOT / "external_uniformerv2"

for p in (str(SRC_DIR), str(EXTERNAL_UNIFORMER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.dataset import ACTION_CLASSES, SEVERITY_CLASSES, VIDEO_EXTENSIONS  # noqa: E402
from models.mvit_model import MViTMultiTask  # noqa: E402
from models.uniformer_model import UniFormerV2MultiTask  # noqa: E402


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mvit_v2_s": {
        "id": "mvit_v2_s",
        "name": "MViT-v2-S",
        "architecture": "Multiscale Vision Transformer (MViT-v2-S)",
        "frames": 16,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "mvit_v2_s" / "checkpoints" / "best_model.pt",
        "normalization": "Dataset mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]",
    },
    "uniformerv2_b16": {
        "id": "uniformerv2_b16",
        "name": "UniFormerV2-B16",
        "architecture": "UniFormerV2-B/16 (CLIP-ViT + Global UniFormer)",
        "frames": 8,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "uniformerv2_b16" / "checkpoints" / "best_model.pt",
        "normalization": "Dataset -> internal CLIP mean/std re-normalization",
    },
}


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon MPS lacks several 3D pooling ops used by MViT-v2-S (max_pool3d_with_indices);
    # CPU on arm64 runs both models reliably in ~1s.
    return torch.device("cpu")


def _severity_breakdown(severity_label: str) -> Tuple[str, str]:
    if severity_label == "No offence":
        return "No Offence", "No Card (Play On)"
    if severity_label == "Offence + No card":
        return "Offence", "No Card"
    if severity_label == "Offence + Yellow card":
        return "Offence", "Yellow Card"
    if severity_label == "Offence + Red card":
        return "Offence", "Red Card"
    return "Unknown", "Unknown"


def inspect_and_preprocess_video(
    video_path: str,
    num_frames: int,
    image_size: int = 224,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Decode video with PyAV and apply the exact preprocessing pipeline from MultiViewFoulDataset."""
    frames: List[np.ndarray] = []
    meta: Dict[str, Any] = {
        "duration_seconds": None,
        "fps": None,
        "width": None,
        "height": None,
        "total_frames": None,
        "sampled_frames": num_frames,
    }

    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                raise ValueError("Uploaded file does not contain a valid video stream.")
            video_stream = container.streams.video[0]
            meta["width"] = video_stream.width
            meta["height"] = video_stream.height
            if video_stream.average_rate:
                meta["fps"] = round(float(video_stream.average_rate), 2)

            if container.duration is not None:
                meta["duration_seconds"] = round(float(container.duration) / 1_000_000.0, 2)
            elif video_stream.duration is not None and video_stream.time_base is not None:
                meta["duration_seconds"] = round(float(video_stream.duration * video_stream.time_base), 2)

            total = video_stream.frames
            if total and total > 0:
                meta["total_frames"] = int(total)
                indices = np.sort(np.linspace(0, total - 1, num_frames).astype(int))
                selected = set(indices.tolist())
                decoded_map: Dict[int, np.ndarray] = {}

                for i, frame in enumerate(container.decode(video=0)):
                    if i in selected:
                        decoded_map[i] = frame.to_ndarray(format="rgb24")

                frames = [decoded_map[i] for i in indices if i in decoded_map]
            else:
                all_frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
                if not all_frames:
                    raise ValueError("Video stream contains zero decodable frames.")
                meta["total_frames"] = len(all_frames)
                if meta["duration_seconds"] is None and meta["fps"]:
                    meta["duration_seconds"] = round(len(all_frames) / meta["fps"], 2)
                indices = np.sort(np.linspace(0, len(all_frames) - 1, num_frames).astype(int))
                frames = [all_frames[i] for i in indices]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode video file: {exc}") from exc

    if not frames:
        raise ValueError("No frames could be decoded from the uploaded video.")

    while len(frames) < num_frames:
        frames.append(frames[-1])

    video = torch.from_numpy(np.stack(frames))
    video = video.permute(3, 0, 1, 2).float() / 255.0

    video = F.interpolate(
        video.unsqueeze(0),
        size=(num_frames, image_size, image_size),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)

    mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
    std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)
    video = (video - mean) / std

    return video, meta


class ModelInferenceService:
    def __init__(self) -> None:
        self.device = _select_device()
        self._lock = threading.Lock()
        self._infer_locks: Dict[str, threading.Lock] = {
            "mvit_v2_s": threading.Lock(),
            "uniformerv2_b16": threading.Lock(),
        }
        self._models: Dict[str, torch.nn.Module] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._load_errors: Dict[str, str] = {}

    def load_all_models(self) -> None:
        for model_id in MODEL_SPECS:
            self.ensure_loaded(model_id)

    def ensure_loaded(self, model_id: str) -> torch.nn.Module:
        if model_id not in MODEL_SPECS:
            raise KeyError(f"Unsupported model id: {model_id}")

        if model_id in self._models:
            return self._models[model_id]

        with self._lock:
            if model_id in self._models:
                return self._models[model_id]

            spec = MODEL_SPECS[model_id]
            ckpt_path: Path = spec["checkpoint_path"]
            if not ckpt_path.is_file():
                err = f"Checkpoint not found at {ckpt_path}"
                self._load_errors[model_id] = err
                raise FileNotFoundError(err)

            t0 = time.perf_counter()
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            state_dict = ckpt["model"] if "model" in ckpt else ckpt

            if model_id == "mvit_v2_s":
                model = MViTMultiTask(
                    num_actions=len(ACTION_CLASSES),
                    num_severities=len(SEVERITY_CLASSES),
                    pretrained=False,
                )
            else:
                model = UniFormerV2MultiTask(
                    num_actions=len(ACTION_CLASSES),
                    num_severities=len(SEVERITY_CLASSES),
                    frames=spec["frames"],
                    checkpoint_path=None,
                )
                # Disable activation checkpointing during eval/inference
                if hasattr(model.backbone, "transformer") and hasattr(model.backbone.transformer, "use_checkpoint"):
                    model.backbone.transformer.use_checkpoint = False

            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()

            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            param_count = sum(p.numel() for p in model.parameters())

            self._models[model_id] = model
            self._metadata[model_id] = {
                "id": model_id,
                "name": spec["name"],
                "architecture": spec["architecture"],
                "loaded": True,
                "device": str(self.device),
                "frames": spec["frames"],
                "image_size": spec["image_size"],
                "views": spec["views"],
                "parameters": param_count,
                "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)),
                "checkpoint_epoch": ckpt.get("epoch"),
                "checkpoint_score": ckpt.get("score"),
                "checkpoint_best_score": ckpt.get("best_score"),
                "load_time_ms": load_ms,
                "normalization": spec["normalization"],
                "action_classes": ACTION_CLASSES,
                "severity_classes": SEVERITY_CLASSES,
            }
            self._load_errors.pop(model_id, None)
            return model

    def get_status(self) -> Dict[str, Any]:
        models_status: Dict[str, Any] = {}
        for model_id, spec in MODEL_SPECS.items():
            if model_id in self._metadata:
                models_status[model_id] = self._metadata[model_id]
            else:
                models_status[model_id] = {
                    "id": model_id,
                    "name": spec["name"],
                    "architecture": spec["architecture"],
                    "loaded": False,
                    "error": self._load_errors.get(model_id),
                    "frames": spec["frames"],
                    "image_size": spec["image_size"],
                    "views": spec["views"],
                    "checkpoint_path": str(spec["checkpoint_path"].relative_to(PROJECT_ROOT)),
                    "action_classes": ACTION_CLASSES,
                    "severity_classes": SEVERITY_CLASSES,
                }
        return {
            "device": str(self.device),
            "supported_extensions": list(VIDEO_EXTENSIONS),
            "models": models_status,
        }

    def _format_logits(
        self,
        logits: torch.Tensor,
        labels: List[str],
    ) -> Dict[str, Any]:
        probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu().tolist()
        scored = [
            {"class_name": label, "confidence": float(prob)}
            for label, prob in zip(labels, probs)
        ]
        scored.sort(key=lambda x: x["confidence"], reverse=True)
        return {
            "predicted_class": scored[0]["class_name"],
            "confidence": scored[0]["confidence"],
            "top2": scored[:2],
            "probabilities": scored,
        }

    def predict_single(
        self,
        model_id: str,
        video_paths: List[str],
    ) -> Dict[str, Any]:
        if not video_paths:
            raise ValueError("At least one video path is required for inference.")

        spec = MODEL_SPECS[model_id]
        model = self.ensure_loaded(model_id)

        prep_start = time.perf_counter()
        view_tensors: List[torch.Tensor] = []
        view_metas: List[Dict[str, Any]] = []
        # Support 1, 2, 3, or up to 4 camera angles; backbone pools mean+max across all V views
        selected_paths = video_paths[:4]
        for path in selected_paths:
            tensor, meta = inspect_and_preprocess_video(
                path,
                num_frames=spec["frames"],
                image_size=spec["image_size"],
            )
            view_tensors.append(tensor)
            view_metas.append(meta)

        actual_views = len(view_tensors)
        # Match MultiViewFoulDataset.__getitem__: pad single-view input to views=2
        if len(view_tensors) == 1:
            view_tensors.append(view_tensors[0].clone())

        batch_tensor = torch.stack(view_tensors, dim=0).unsqueeze(0).to(self.device)
        prep_ms = round((time.perf_counter() - prep_start) * 1000.0, 1)

        infer_start = time.perf_counter()
        with self._infer_locks[model_id]:
            with torch.no_grad():
                severity_logits, action_logits = model(batch_tensor)
        infer_ms = round((time.perf_counter() - infer_start) * 1000.0, 1)

        action_res = self._format_logits(action_logits, ACTION_CLASSES)
        severity_res = self._format_logits(severity_logits, SEVERITY_CLASSES)
        offence_status, card_decision = _severity_breakdown(severity_res["predicted_class"])

        view_phrase = f"{actual_views} camera angle{'s' if actual_views > 1 else ''}"
        summary = (
            f"Fusing {view_phrase}, {spec['name']} classified the incident as '{action_res['predicted_class']}' "
            f"({action_res['confidence'] * 100:.1f}% confidence) with decision "
            f"'{severity_res['predicted_class']}' ({severity_res['confidence'] * 100:.1f}% confidence)."
        )

        return {
            "model_id": model_id,
            "model_name": spec["name"],
            "architecture": spec["architecture"],
            "frames_sampled": spec["frames"],
            "views_used": actual_views,
            "preprocessing_time_ms": prep_ms,
            "inference_time_ms": infer_ms,
            "total_time_ms": round(prep_ms + infer_ms, 1),
            "video_metadata": view_metas[0],
            "secondary_video_metadata": view_metas[1] if len(view_metas) > 1 else None,
            "view_metadata_list": view_metas,
            "action": action_res,
            "severity": {
                **severity_res,
                "offence_status": offence_status,
                "card_decision": card_decision,
            },
            "summary": summary,
        }
