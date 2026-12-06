"""Inference service for all trained multi-view foul recognition models."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
EXTERNAL_UNIFORMER_DIR = PROJECT_ROOT / "external_uniformerv2"
EXTERNAL_VJEPA_DIR = PROJECT_ROOT / "external_vjepa2"
EXTERNAL_TCCLIP_DIR = PROJECT_ROOT / "external_tc_clip"

for p in (str(SRC_DIR), str(EXTERNAL_UNIFORMER_DIR), str(EXTERNAL_VJEPA_DIR), str(EXTERNAL_TCCLIP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.dataset import ACTION_CLASSES, SEVERITY_CLASSES, VIDEO_EXTENSIONS  # noqa: E402
from models.mvit_model import MViTMultiTask  # noqa: E402
from models.slowfast_model import SlowFastR50MultiTask  # noqa: E402
from models.tc_clip_model import TCCLIPMultiTask  # noqa: E402
from models.uniformer_model import UniFormerV2MultiTask  # noqa: E402
from models.videomae_model import VideoMAEMultiTask  # noqa: E402
from models.vjepa_model import VJEPA2MultiTask  # noqa: E402


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "mvit_v2_s": {
        "id": "mvit_v2_s",
        "name": "MViT-v2-S",
        "architecture": "Multiscale Vision Transformer (MViT-v2-S)",
        "frames": 16,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "mvit_v2_s" / "checkpoints" / "best_model.pt",
        "mean": [0.45, 0.45, 0.45],
        "std": [0.225, 0.225, 0.225],
        "resize_mode": "trilinear",
        "normalization": "mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]",
    },
    "uniformerv2_b16": {
        "id": "uniformerv2_b16",
        "name": "UniFormerV2-B16",
        "architecture": "UniFormerV2-B/16 (CLIP-ViT + Global UniFormer)",
        "frames": 8,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "uniformerv2_b16" / "checkpoints" / "best_model.pt",
        "mean": [0.45, 0.45, 0.45],
        "std": [0.225, 0.225, 0.225],
        "resize_mode": "trilinear",
        "normalization": "Dataset -> internal CLIP mean/std re-normalization",
    },
    "vjepa2_base": {
        "id": "vjepa2_base",
        "name": "V-JEPA 2.1 Base",
        "architecture": "V-JEPA 2.1 ViT-B/16 (VARS Attention Fusion)",
        "frames": 16,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "vjepa2_base" / "checkpoints" / "best_model.pth.tar",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "resize_mode": "center_crop",
        "normalization": "ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]",
    },
    "videomae_base": {
        "id": "videomae_base",
        "name": "VideoMAE Base",
        "architecture": "VideoMAE-B/16 (VARS Attention Fusion)",
        "frames": 16,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "videomae_base" / "checkpoints" / "best_model.pth.tar",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "resize_mode": "center_crop",
        "normalization": "ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]",
    },
    "slowfast_r50": {
        "id": "slowfast_r50",
        "name": "SlowFast-R50",
        "architecture": "SlowFast ResNet-50 (Dual-Pathway Max Fusion)",
        "frames": 32,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "slowfast_r50" / "checkpoints" / "best_model.pt",
        "mean": [0.45, 0.45, 0.45],
        "std": [0.225, 0.225, 0.225],
        "resize_mode": "bilinear",
        "normalization": "mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]",
    },
    "tc_clip": {
        "id": "tc_clip",
        "name": "TC-CLIP",
        "architecture": "TC-CLIP ViT-B/16 (Temporal Contextualization + Max Fusion)",
        "frames": 16,
        "image_size": 224,
        "views": 2,
        "checkpoint_path": PROJECT_ROOT / "outputs" / "tc_clip" / "checkpoints" / "best_model.pt",
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "resize_mode": "bilinear",
        "normalization": "CLIP mean=[0.481, 0.458, 0.408], std=[0.269, 0.261, 0.276]",
    },
}


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon MPS lacks several 3D pooling ops used by MViT-v2-S;
    # CPU on arm64 runs all models reliably in ~1-3s.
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
    mean_vals: List[float] | None = None,
    std_vals: List[float] | None = None,
    resize_mode: str = "trilinear",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Decode video with PyAV and apply model-specific resizing and normalization."""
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

    # (T, H, W, C) -> (C, T, H, W) float in [0, 1]
    video = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float() / 255.0

    if resize_mode == "center_crop":
        # Match VARS preprocessing: Resize shorter side to 256 then CenterCrop(224)
        _, t_len, h, w = video.shape
        short_target = int(image_size * 256 / 224)
        scale = short_target / min(h, w)
        new_h, new_w = max(image_size, int(round(h * scale))), max(image_size, int(round(w * scale)))
        # F.interpolate on (T, C, H, W)
        tchw = video.permute(1, 0, 2, 3)
        tchw = F.interpolate(tchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
        top = (new_h - image_size) // 2
        left = (new_w - image_size) // 2
        tchw = tchw[:, :, top : top + image_size, left : left + image_size]
        video = tchw.permute(1, 0, 2, 3).contiguous()
    elif resize_mode == "bilinear":
        tchw = video.permute(1, 0, 2, 3)
        tchw = F.interpolate(tchw, size=(image_size, image_size), mode="bilinear", align_corners=False)
        video = tchw.permute(1, 0, 2, 3).contiguous()
    else:
        video = F.interpolate(
            video.unsqueeze(0),
            size=(num_frames, image_size, image_size),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)

    m = mean_vals or [0.45, 0.45, 0.45]
    s = std_vals or [0.225, 0.225, 0.225]
    mean = torch.tensor(m).view(3, 1, 1, 1)
    std = torch.tensor(s).view(3, 1, 1, 1)
    video = (video - mean) / std

    return video, meta


class ModelInferenceService:
    def __init__(self) -> None:
        self.device = _select_device()
        self._lock = threading.Lock()
        self._infer_locks: Dict[str, threading.Lock] = {
            mid: threading.Lock() for mid in MODEL_SPECS
        }
        self._models: Dict[str, torch.nn.Module] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._load_errors: Dict[str, str] = {}

    def load_all_models(self) -> None:
        for model_id in MODEL_SPECS:
            try:
                self.ensure_loaded(model_id)
            except Exception as exc:
                self._load_errors[model_id] = str(exc)
                print(f"[PITCHVISION AI] Failed loading {model_id}: {exc}")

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
            ckpt_epoch = None
            ckpt_score = None
            ckpt_best_score = None

            if model_id == "mvit_v2_s":
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                state_dict = ckpt["model"] if "model" in ckpt else ckpt
                model = MViTMultiTask(
                    num_actions=len(ACTION_CLASSES),
                    num_severities=len(SEVERITY_CLASSES),
                    pretrained=False,
                )
                model.load_state_dict(state_dict, strict=True)
                ckpt_epoch = ckpt.get("epoch")
                ckpt_score = ckpt.get("score")
                ckpt_best_score = ckpt.get("best_score")

            elif model_id == "uniformerv2_b16":
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                state_dict = ckpt["model"] if "model" in ckpt else ckpt
                model = UniFormerV2MultiTask(
                    num_actions=len(ACTION_CLASSES),
                    num_severities=len(SEVERITY_CLASSES),
                    frames=spec["frames"],
                    checkpoint_path=None,
                )
                if hasattr(model.backbone, "transformer") and hasattr(model.backbone.transformer, "use_checkpoint"):
                    model.backbone.transformer.use_checkpoint = False
                model.load_state_dict(state_dict, strict=True)
                ckpt_epoch = ckpt.get("epoch")
                ckpt_score = ckpt.get("score")
                ckpt_best_score = ckpt.get("best_score")

            elif model_id == "vjepa2_base":
                model = VJEPA2MultiTask()
                ckpt = model.load_checkpoint(str(ckpt_path))
                ckpt_epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None

            elif model_id == "videomae_base":
                model = VideoMAEMultiTask()
                ckpt = model.load_checkpoint(str(ckpt_path))
                ckpt_epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
                raw_score = ckpt.get("score") if isinstance(ckpt, dict) else None
                ckpt_score = raw_score / 100.0 if isinstance(raw_score, (int, float)) and raw_score > 1 else raw_score
                ckpt_best_score = ckpt_score

            elif model_id == "slowfast_r50":
                model = SlowFastR50MultiTask()
                ckpt = model.load_checkpoint(str(ckpt_path))
                ckpt_score = ckpt.get("score") if isinstance(ckpt, dict) else None
                ckpt_best_score = ckpt_score

            elif model_id == "tc_clip":
                model = TCCLIPMultiTask()
                ckpt = model.load_checkpoint(str(ckpt_path))
                ckpt_score = ckpt.get("score") if isinstance(ckpt, dict) else None
                ckpt_best_score = ckpt_score

            else:
                raise KeyError(f"No loader configured for {model_id}")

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
                "checkpoint_epoch": ckpt_epoch,
                "checkpoint_score": ckpt_score,
                "checkpoint_best_score": ckpt_best_score,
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
        selected_paths = video_paths[:4]
        for path in selected_paths:
            tensor, meta = inspect_and_preprocess_video(
                path,
                num_frames=spec["frames"],
                image_size=spec["image_size"],
                mean_vals=spec["mean"],
                std_vals=spec["std"],
                resize_mode=spec.get("resize_mode", "trilinear"),
            )
            view_tensors.append(tensor)
            view_metas.append(meta)

        actual_views = len(view_tensors)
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
