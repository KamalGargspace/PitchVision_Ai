"""VideoMAE Base Multi-View Foul Recognition wrapper matching trained VARS checkpoint."""

import torch
import torch.nn as nn
from transformers import VideoMAEConfig, VideoMAEModel

from models.vars_aggregate import MVAggregate


class VideoMAEEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = VideoMAEConfig(
            num_frames=16,
            image_size=224,
            patch_size=16,
            tubelet_size=2,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            qkv_bias=True,
            use_mean_pooling=True,
        )
        self.encoder = VideoMAEModel(cfg)
        self.norm = nn.LayerNorm(768)

    def forward(self, clip):
        # MVAggregate passes (N, C, T, H, W); VideoMAEModel expects (N, T, C, H, W)
        pixel_values = clip.permute(0, 2, 1, 3, 4).contiguous()
        hidden = self.encoder(pixel_values=pixel_values).last_hidden_state
        return self.norm(hidden.mean(dim=1))


class VideoMAEMultiTask(nn.Module):
    """VARS MVNetwork(VideoMAE-Base) returning (severity_logits, action_logits)."""

    def __init__(self):
        super().__init__()
        self.mvnetwork = MVAggregate(
            model=VideoMAEEncoder(),
            feat_dim=768,
            agr_type="attention",
        )

    def load_checkpoint(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw_state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        # Map legacy HF VideoMAE query.bias / value.bias keys to q_bias / v_bias
        mapped_state = {}
        for k, v in raw_state.items():
            if k.endswith(".attention.attention.query.bias"):
                new_k = k[: -len("query.bias")] + "q_bias"
            elif k.endswith(".attention.attention.value.bias"):
                new_k = k[: -len("value.bias")] + "v_bias"
            else:
                new_k = k
            mapped_state[new_k] = v

        self.load_state_dict(mapped_state, strict=True)
        return ckpt

    def forward(self, videos):
        # videos: (B, V, C, T, H, W) normalized with ImageNet mean/std
        severity_logits, action_logits, _ = self.mvnetwork(videos)
        return severity_logits.reshape(-1, 4), action_logits.reshape(-1, 8)
