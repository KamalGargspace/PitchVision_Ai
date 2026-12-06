"""V-JEPA 2.1 Base Multi-View Foul Recognition wrapper matching trained vast.ai checkpoint."""

import os
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTERNAL_VJEPA_DIR = os.path.join(PROJECT_ROOT, "external_vjepa2")
if EXTERNAL_VJEPA_DIR not in sys.path:
    sys.path.insert(0, EXTERNAL_VJEPA_DIR)

from app.vjepa_2_1.models.vision_transformer import vit_base  # noqa: E402
from models.vars_aggregate import MVAggregate  # noqa: E402


class VJEPA2VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = vit_base(
            img_size=(384, 384),
            patch_size=16,
            num_frames=64,
            tubelet_size=2,
            use_sdpa=True,
            use_rope=True,
            interpolate_rope=True,
            img_temporal_dim_size=1,
            use_activation_checkpointing=False,
        )

    def forward(self, clip):
        return self.encoder(clip).mean(dim=1)


class VJEPA2MultiTask(nn.Module):
    """MVAggregate(V-JEPA 2.1 ViT-B/16) returning (severity_logits, action_logits)."""

    def __init__(self):
        super().__init__()
        self.mvaggregate = MVAggregate(
            model=VJEPA2VideoEncoder(),
            feat_dim=768,
            agr_type="attention",
        )

    def load_checkpoint(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.mvaggregate.load_state_dict(state, strict=True)
        return ckpt

    def forward(self, videos):
        # videos: (B, V, C, T, H, W) normalized with ImageNet mean/std
        severity_logits, action_logits, _ = self.mvaggregate(videos)
        return severity_logits.reshape(-1, 4), action_logits.reshape(-1, 8)
