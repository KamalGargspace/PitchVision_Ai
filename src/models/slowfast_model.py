"""SlowFast-R50 Multi-View Foul Recognition wrapper matching trained VARS checkpoint."""

import torch
import torch.nn as nn
from pytorchvideo.models.hub import slowfast_r50


class SlowFastBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = slowfast_r50(pretrained=False)
        self.net.blocks[6].proj = nn.Identity()

    def forward(self, x):
        # x: (N, C, T, H, W)
        t = x.shape[2]
        index = torch.linspace(0, t - 1, t // 4, device=x.device).long()
        slow = x.index_select(2, index)
        return self.net([slow, x])


class SlowFastR50MultiTask(nn.Module):
    """VARSNetwork(slowfast_r50, pooling='max') returning (severity_logits, action_logits)."""

    def __init__(self):
        super().__init__()
        self.backbone = SlowFastBackbone()
        feature_size = 2304
        self.severity_head = nn.Sequential(
            nn.Linear(feature_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4),
        )
        self.action_head = nn.Sequential(
            nn.Linear(feature_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 8),
        )

    def load_checkpoint(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.load_state_dict(state, strict=True)
        return ckpt

    def forward(self, videos):
        # videos: (B, V, C, T=32, H=224, W=224)
        batch_size, views = videos.shape[:2]
        features = self.backbone(videos.flatten(0, 1))
        features = features.reshape(batch_size, views, -1).max(dim=1).values
        return self.severity_head(features), self.action_head(features)
