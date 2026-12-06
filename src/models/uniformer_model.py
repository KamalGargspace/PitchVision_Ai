import os
import sys
import torch
import torch.nn as nn

REPO_DIR = "/kaggle/working/SoccerNet_MVFoul_Project/external_uniformerv2"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import slowfast.models.uniformerv2_model as u_model


class UniFormerV2MultiTask(nn.Module):
    def __init__(
        self,
        num_actions=8,
        num_severities=4,
        frames=8,
        checkpoint_path=None
    ):
        super().__init__()
        self.backbone = u_model.uniformerv2_b16(
            pretrained=False,
            use_checkpoint=True,
            checkpoint_num=[12],
            t_size=frames,
            dw_reduction=1.5,
            backbone_drop_path_rate=0.2,
            drop_path_rate=0.2,
            cls_dropout=0.3,
            temporal_downsample=False,
            num_classes=400
        )

        if checkpoint_path and os.path.isfile(checkpoint_path):
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if "model_state" in state:
                state = state["model_state"]
            elif "state_dict" in state:
                state = state["state_dict"]

            cleaned = {}
            for k, v in state.items():
                if "proj" in k or "head" in k:
                    continue
                new_k = k[len("backbone."):] if k.startswith("backbone.") else k
                cleaned[new_k] = v

            missing, unexpected = self.backbone.load_state_dict(cleaned, strict=False)
            print(f"Loaded UniFormerV2 weights | Missing: {len(missing)} | Unexpected: {len(unexpected)}")

        # Replace final classification projection with Identity to extract 768-d features
        if hasattr(self.backbone, "transformer") and hasattr(self.backbone.transformer, "proj"):
            self.backbone.transformer.proj = nn.Identity()
        elif hasattr(self.backbone, "head"):
            self.backbone.head = nn.Identity()

        with torch.no_grad():
            dummy = torch.zeros(1, 3, frames, 224, 224)
            feature_size = self.backbone(dummy).shape[-1]

        fused_size = feature_size * 2

        self.action_head = nn.Sequential(
            nn.LayerNorm(fused_size),
            nn.Dropout(0.4),
            nn.Linear(fused_size, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_actions)
        )

        self.severity_head = nn.Sequential(
            nn.LayerNorm(fused_size),
            nn.Dropout(0.4),
            nn.Linear(fused_size, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_severities)
        )

        self.register_buffer("ds_mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1))
        self.register_buffer("ds_std", torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1))
        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1, 1))
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1, 1))

    def forward(self, videos):
        b, v, c, t, h, w = videos.shape
        x = videos.reshape(b * v, c, t, h, w)

        x = x * self.ds_std + self.ds_mean
        x = (x - self.clip_mean) / self.clip_std

        feat = self.backbone(x).reshape(b, v, -1)
        fused = torch.cat([feat.mean(dim=1), feat.max(dim=1)[0]], dim=-1)

        return self.severity_head(fused), self.action_head(fused)
