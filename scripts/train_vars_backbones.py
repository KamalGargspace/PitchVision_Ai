import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from vars.data.dataset import MultiViewFoulDataset
from vars.models.backbones import NORMALIZATION, SUPPORTED_BACKBONES
from vars.models.network import VARSNetwork
from vars.training.metrics import compute_class_weights
from vars.training.trainer import Trainer
from vars.utils.config import load_config
from vars.utils.seed import set_seed


def parse_args():
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    data_cfg, train_cfg = config["dataset"], config["training"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=SUPPORTED_BACKBONES)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", default=None, help="TC-CLIP .pth file")
    parser.add_argument("--dataset", default=data_cfg["root"])
    parser.add_argument("--output", default=config["output"]["root"])
    parser.add_argument("--pooling", default=config["model"]["pooling"],
                        choices=["max", "mean", "attention"])
    parser.add_argument("--image-size", type=int, default=data_cfg["image_size"])
    parser.add_argument("--views", type=int, default=data_cfg["views"])
    parser.add_argument("--epochs", type=int, default=train_cfg["epochs"])
    parser.add_argument("--workers", type=int, default=train_cfg["workers"])
    parser.add_argument("--weight-decay", type=float, default=train_cfg["weight_decay"])
    parser.add_argument("--seed", type=int, default=train_cfg["seed"])
    for name, kind in [("frames", int), ("batch_size", int), ("accum_steps", int),
                       ("backbone_lr", float), ("head_lr", float)]:
        parser.add_argument("--" + name.replace("_", "-"), type=kind, default=None)

    args = parser.parse_args()
    for key, value in config["models"][args.backbone].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    mean, std = NORMALIZATION[args.backbone]
    datasets = {
        split: MultiViewFoulDataset(args.dataset, split, args.frames,
                                    args.image_size, args.views, mean, std)
        for split in ["Train", "Valid", "Test"]
    }
    loaders = {
        split: DataLoader(ds, batch_size=args.batch_size, shuffle=split == "Train",
                          num_workers=args.workers, pin_memory=True)
        for split, ds in datasets.items()
    }

    model = VARSNetwork(args.backbone, args.pooling, args.checkpoint).to(device)

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.backbone_lr},
         {"params": head_params, "lr": args.head_lr}],
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    samples = datasets["Train"].samples
    severity_weights = compute_class_weights(samples, "severity", 4).to(device)
    action_weights = compute_class_weights(samples, "action", 8).to(device)

    output_dir = os.path.join(args.output, args.model_name)
    trainer = Trainer(model, optimizer, scheduler, device, output_dir,
                      severity_weights, action_weights, args.accum_steps)

    best_path = trainer.fit(loaders["Train"], loaders["Valid"], args.epochs)
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    metrics = trainer.evaluate(loaders["Test"])

    print("\nTEST METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
