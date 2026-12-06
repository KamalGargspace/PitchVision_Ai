"""TC-CLIP Multi-View Foul Recognition wrapper matching trained VARS checkpoint."""

import os
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXTERNAL_TCCLIP_DIR = os.path.join(PROJECT_ROOT, "external_tc_clip")
if EXTERNAL_TCCLIP_DIR not in sys.path:
    sys.path.insert(0, EXTERNAL_TCCLIP_DIR)

from clip.vision_transformer_tc import TCVisionTransformer  # noqa: E402


class TCCLIPBackbone(nn.Module):
    """Visual encoder of TC-CLIP (temporal contextualization), offline-constructed."""

    def __init__(self):
        super().__init__()
        design = {
            "vision_model": "TCVisionTransformer",
            "vision_block": "TCAttentionBlock",
            "text_block": "ResidualAttentionBlock",
            "use_custom_attention": True,
            "context_length": 30,
            "temporal_length": 16,
            "vision_depth": 0,
            "language_depth": 1,
            "vision_ctx": 0,
            "language_ctx": 0,
            "positional_embedding_type": "space",
            "local_global_bias": True,
            "context_token_k": 96,
            "seed_token_a": 0.3,
            "tome_r": 100,
            "tome_d": 0,
        }
        self.visual = TCVisionTransformer(
            input_resolution=224,
            patch_size=16,
            num_frames=design["temporal_length"],
            width=768,
            layers=12,
            heads=12,
            output_dim=512,
            design_details=design,
        ).float()

    def forward(self, x):
        # x: (N, C, T=16, H=224, W=224) -> TCVisionTransformer expects (N, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        cls_tokens = self.visual(x, return_layer_num=[11])[0]
        return cls_tokens[:, -1].mean(dim=1)


class TCCLIPMultiTask(nn.Module):
    """VARSNetwork(tc_clip, pooling='max') returning (severity_logits, action_logits)."""

    def __init__(self):
        super().__init__()
        self.backbone = TCCLIPBackbone()
        feature_size = 512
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
        # videos: (B, V, C, T=16, H=224, W=224)
        batch_size, views = videos.shape[:2]
        features = self.backbone(videos.flatten(0, 1))
        features = features.reshape(batch_size, views, -1).max(dim=1).values
        return self.severity_head(features), self.action_head(features)
