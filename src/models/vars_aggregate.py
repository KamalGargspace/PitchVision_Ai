"""Multi-view aggregation modules adapted from SoccerNet/sn-mvfoul (VARS)."""

import torch
from torch import nn


def batch_tensor(tensor, dim=1, squeeze=False):
    batch_size, dim_size = tensor.shape[0], tensor.shape[dim]
    returned_size = list(tensor.shape)
    returned_size[0] = batch_size * dim_size
    returned_size[dim] = 1
    if squeeze:
        return tensor.transpose(0, dim).reshape(returned_size).squeeze_(dim)
    return tensor.transpose(0, dim).reshape(returned_size)


def unbatch_tensor(tensor, batch_size, dim=1, unsqueeze=False):
    fake_batch_size = tensor.shape[0]
    nb_chunks = int(fake_batch_size / batch_size)
    if unsqueeze:
        return torch.cat(torch.chunk(tensor.unsqueeze_(dim), nb_chunks, dim=0), dim=dim).contiguous()
    return torch.cat(torch.chunk(tensor, nb_chunks, dim=0), dim=dim).contiguous()


class WeightedAggregate(nn.Module):
    def __init__(self, model, feat_dim, lifting_net=None):
        super().__init__()
        self.model = model
        self.lifting_net = lifting_net if lifting_net is not None else nn.Sequential()
        self.feature_dim = feat_dim

        r1, r2 = -1, 1
        self.attention_weights = nn.Parameter((r1 - r2) * torch.rand(feat_dim, feat_dim) + r2)
        self.normReLu = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.ReLU(),
        )
        self.relu = nn.ReLU()

    def forward(self, mvimages):
        B, V, C, D, H, W = mvimages.shape
        aux = self.lifting_net(
            unbatch_tensor(self.model(batch_tensor(mvimages, dim=1, squeeze=True)), B, dim=1, unsqueeze=True)
        )

        aux = torch.matmul(aux, self.attention_weights)
        aux_t = aux.permute(0, 2, 1)

        prod = torch.bmm(aux, aux_t)
        relu_res = self.relu(prod)

        aux_sum = torch.sum(torch.reshape(relu_res, (B, V * V)).T, dim=0).unsqueeze(0)
        final_attention_weights = torch.div(
            torch.reshape(relu_res, (B, V * V)).T,
            aux_sum.squeeze(0).clamp_min(1e-8),
        ).T
        final_attention_weights = torch.reshape(final_attention_weights, (B, V, V))
        final_attention_weights = torch.sum(final_attention_weights, 1)

        output = torch.mul(aux.squeeze(0) if B == 1 else aux, final_attention_weights.unsqueeze(-1))
        output = torch.sum(output, 1)

        return output.reshape(B, -1), final_attention_weights


class ViewMaxAggregate(nn.Module):
    def __init__(self, model, lifting_net=None):
        super().__init__()
        self.model = model
        self.lifting_net = lifting_net if lifting_net is not None else nn.Sequential()

    def forward(self, mvimages):
        B, V, C, D, H, W = mvimages.shape
        aux = self.lifting_net(
            unbatch_tensor(self.model(batch_tensor(mvimages, dim=1, squeeze=True)), B, dim=1, unsqueeze=True)
        )
        pooled_view = torch.max(aux, dim=1)[0]
        return pooled_view.reshape(B, -1), aux


class ViewAvgAggregate(nn.Module):
    def __init__(self, model, lifting_net=None):
        super().__init__()
        self.model = model
        self.lifting_net = lifting_net if lifting_net is not None else nn.Sequential()

    def forward(self, mvimages):
        B, V, C, D, H, W = mvimages.shape
        aux = self.lifting_net(
            unbatch_tensor(self.model(batch_tensor(mvimages, dim=1, squeeze=True)), B, dim=1, unsqueeze=True)
        )
        pooled_view = torch.mean(aux, dim=1)
        return pooled_view.reshape(B, -1), aux


class MVAggregate(nn.Module):
    def __init__(self, model, agr_type="max", feat_dim=768, lifting_net=None):
        super().__init__()
        self.agr_type = agr_type

        self.inter = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.Linear(feat_dim, feat_dim),
        )

        self.fc_offence = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.Linear(feat_dim, 4),
        )

        self.fc_action = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.Linear(feat_dim, 8),
        )

        if self.agr_type == "max":
            self.aggregation_model = ViewMaxAggregate(model=model, lifting_net=lifting_net)
        elif self.agr_type == "mean":
            self.aggregation_model = ViewAvgAggregate(model=model, lifting_net=lifting_net)
        else:
            self.aggregation_model = WeightedAggregate(model=model, feat_dim=feat_dim, lifting_net=lifting_net)

    def forward(self, mvimages):
        pooled_view, attention = self.aggregation_model(mvimages)
        inter = self.inter(pooled_view)
        pred_action = self.fc_action(inter)
        pred_offence_severity = self.fc_offence(inter)
        return pred_offence_severity, pred_action, attention
