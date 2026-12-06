#20
import os
import json
import pandas as pd
import torch
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        device,
        output_dir,
        scheduler=None,
        action_weights=None,
        severity_weights=None,
        accum_steps=8
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.output_dir = output_dir
        self.accum_steps = accum_steps

        self.action_loss = torch.nn.CrossEntropyLoss(
            weight=action_weights.to(device) if action_weights is not None else None,
            label_smoothing=0.05
        )
        self.severity_loss = torch.nn.CrossEntropyLoss(
            weight=severity_weights.to(device) if severity_weights is not None else None,
            label_smoothing=0.05
        )

        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.history = []
        self.best_score = -1.0
        self.start_epoch = 1

        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

    def calculate_metrics(self, true, pred):
        return {
            "accuracy": accuracy_score(true, pred),
            "balanced_accuracy": balanced_accuracy_score(true, pred),
            "f1_macro": f1_score(true, pred, average="macro", zero_division=0)
        }

    def run_epoch(self, loader, training):
        self.model.train(training)
        total_loss = 0.0
        true_action, pred_action = [], []
        true_severity, pred_severity = [], []

        if training:
            self.optimizer.zero_grad(set_to_none=True)

        for step, (videos, severity, action, _) in enumerate(tqdm(loader)):
            videos = videos.to(self.device, non_blocking=True)
            severity = severity.to(self.device, non_blocking=True)
            action = action.to(self.device, non_blocking=True)

            # Random horizontal flip during training
            if training and torch.rand(1).item() < 0.5:
                videos = torch.flip(videos, dims=[-1])

            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=self.use_amp,
                    dtype=torch.float16
                ):
                    severity_logits, action_logits = self.model(videos)
                    loss_s = self.severity_loss(severity_logits, severity)
                    loss_a = self.action_loss(action_logits, action)
                    loss = (loss_s + loss_a) / self.accum_steps

                if training:
                    self.scaler.scale(loss).backward()

                    if (step + 1) % self.accum_steps == 0 or (step + 1) == len(loader):
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * self.accum_steps
            true_action.extend(action.cpu().tolist())
            pred_action.extend(action_logits.argmax(1).detach().cpu().tolist())
            true_severity.extend(severity.cpu().tolist())
            pred_severity.extend(severity_logits.argmax(1).detach().cpu().tolist())

        return {
            "loss": total_loss / max(len(loader), 1),
            "action": self.calculate_metrics(true_action, pred_action),
            "severity": self.calculate_metrics(true_severity, pred_severity)
        }

    def save_checkpoint(self, epoch, score, best):
        checkpoint = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "score": score,
            "best_score": self.best_score,
            "history": self.history
        }
        ckpt_dir = os.path.join(self.output_dir, "checkpoints")
        last_path = os.path.join(ckpt_dir, "last_model.pt")
        tmp_path = last_path + ".tmp"
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, last_path)

        if best:
            torch.save(checkpoint, os.path.join(ckpt_dir, "best_model.pt"))

    def fit(self, train_loader, valid_loader, epochs):
        for epoch in range(self.start_epoch, epochs + 1):
            train = self.run_epoch(train_loader, True)
            valid = self.run_epoch(valid_loader, False)

            if self.scheduler is not None:
                self.scheduler.step()

            score = (
                valid["action"]["balanced_accuracy"] +
                valid["severity"]["balanced_accuracy"]
            ) / 2.0

            row = {
                "epoch": epoch,
                "train_loss": train["loss"],
                "valid_loss": valid["loss"],
                "valid_action_acc": valid["action"]["accuracy"],
                "valid_action_bal_acc": valid["action"]["balanced_accuracy"],
                "valid_action_f1": valid["action"]["f1_macro"],
                "valid_severity_acc": valid["severity"]["accuracy"],
                "valid_severity_bal_acc": valid["severity"]["balanced_accuracy"],
                "valid_severity_f1": valid["severity"]["f1_macro"],
                "valid_score": score
            }
            self.history.append(row)

            is_best = score > self.best_score
            if is_best:
                self.best_score = score

            self.save_checkpoint(epoch, score, is_best)
            pd.DataFrame(self.history).to_csv(
                os.path.join(self.output_dir, "history.csv"), index=False
            )

            print(
                f"\nEpoch {epoch}/{epochs} | Train Loss: {train['loss']:.4f} | Val Loss: {valid['loss']:.4f}"
                f"\nAction Bal Acc: {valid['action']['balanced_accuracy']:.4f} (F1: {valid['action']['f1_macro']:.4f})"
                f"\nSeverity Bal Acc: {valid['severity']['balanced_accuracy']:.4f} (F1: {valid['severity']['f1_macro']:.4f})"
                f"\nCombined Score: {score:.4f}"
            )
        return self.best_score

    def evaluate(self, loader):
        best_path = os.path.join(self.output_dir, "checkpoints", "best_model.pt")
        ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        res = self.run_epoch(loader, training=False)
        metrics = {
            "action_accuracy": res["action"]["accuracy"],
            "action_balanced_accuracy": res["action"]["balanced_accuracy"],
            "action_f1_macro": res["action"]["f1_macro"],
            "severity_accuracy": res["severity"]["accuracy"],
            "severity_balanced_accuracy": res["severity"]["balanced_accuracy"],
            "severity_f1_macro": res["severity"]["f1_macro"]
        }
        with open(os.path.join(self.output_dir, "test_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)
        return metrics
