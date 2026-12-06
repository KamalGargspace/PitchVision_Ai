import os
import sys
from collections import Counter
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.dataset import MultiViewFoulDataset, ACTION_CLASSES, SEVERITY_CLASSES
from models.uniformer_model import UniFormerV2MultiTask
from training.trainer import Trainer


DATASET_ROOT = os.environ["DATASET_ROOT"]
OUTPUT_DIR = os.path.join(ROOT, "outputs", "uniformerv2_b16")
PRETRAINED_CKPT = os.path.join(
    ROOT, "external_uniformerv2", "pretrained", "k400+k710_uniformerv2_b16_8x224.pyth"
)

EPOCHS = int(os.environ.get("EPOCHS", "15"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
ACCUM_STEPS = int(os.environ.get("ACCUM_STEPS", "8"))
FRAMES = 8
WORKERS = 2

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_dataset = MultiViewFoulDataset(DATASET_ROOT, "Train", frames=FRAMES, image_size=224, views=2)
valid_dataset = MultiViewFoulDataset(DATASET_ROOT, "Valid", frames=FRAMES, image_size=224, views=2)
test_dataset = MultiViewFoulDataset(DATASET_ROOT, "Test", frames=FRAMES, image_size=224, views=2)


def loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=WORKERS,
        pin_memory=True,
        persistent_workers=WORKERS > 0
    )


train_loader = loader(train_dataset, True)
valid_loader = loader(valid_dataset, False)
test_loader = loader(test_dataset, False)

num_actions = len(ACTION_CLASSES)
num_severities = len(SEVERITY_CLASSES)


def compute_weights(labels, num_classes):
    counts = Counter(labels)
    weights = [1.0 / ((counts.get(i, 1)) ** 0.5) for i in range(num_classes)]
    w = torch.tensor(weights, dtype=torch.float32)
    return w / w.mean()


action_weights = compute_weights([s["action"] for s in train_dataset.samples], num_actions)
severity_weights = compute_weights([s["severity"] for s in train_dataset.samples], num_severities)

model = UniFormerV2MultiTask(
    num_actions=num_actions,
    num_severities=num_severities,
    frames=FRAMES,
    checkpoint_path=PRETRAINED_CKPT
).to(device)

optimizer = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": 1.5e-5},
    {"params": model.action_head.parameters(), "lr": 1e-4},
    {"params": model.severity_head.parameters(), "lr": 1e-4},
], weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    device=device,
    output_dir=OUTPUT_DIR,
    scheduler=scheduler,
    action_weights=action_weights,
    severity_weights=severity_weights,
    accum_steps=ACCUM_STEPS
)

trainer.fit(train_loader, valid_loader, EPOCHS)

print("\nEvaluating best UniFormerV2 checkpoint...")
metrics = trainer.evaluate(test_loader)

print("\nFINAL UNIFORMERV2 TEST RESULTS")
for key, value in metrics.items():
    print(f"{key}: {value:.4f}")

print("\nModel saved at:", OUTPUT_DIR)
