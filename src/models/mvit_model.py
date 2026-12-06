#12
import torch
import torch.nn as nn
from torchvision.models.video import mvit_v2_s, MViT_V2_S_Weights


class MViTMultiTask(nn.Module):
    def __init__(self, num_actions=7, num_severities=4, pretrained=True):
        super().__init__()
        weights = MViT_V2_S_Weights.DEFAULT if pretrained else None
        self.backbone = mvit_v2_s(weights=weights)

        feature_size = self.backbone.head[1].in_features
        self.backbone.head = nn.Identity()

        # Concatenating mean + max across views doubles feature_size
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

    def forward(self, videos):
        b, v, c, t, h, w = videos.shape
        x = videos.reshape(b * v, c, t, h, w)
        feat = self.backbone(x).reshape(b, v, -1)

        # Combine mean and max pooling across camera views
        feat_mean = feat.mean(dim=1)
        feat_max = feat.max(dim=1)[0]
        fused = torch.cat([feat_mean, feat_max], dim=-1)

        return self.severity_head(fused), self.action_head(fused)
