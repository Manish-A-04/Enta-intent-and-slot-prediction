import json
import math
import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

class Trainer:
    def __init__(self, model, train_loader, val_loader, cfg, evaluator_fn=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = cfg["device"]
        self.evaluator_fn = evaluator_fn
        self.model.to(self.device)
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".bias") or "norm" in name.lower() or "crf" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": cfg["weight_decay"]},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=cfg["learning_rate"],
            betas=(0.9, 0.98),
            eps=1e-9
        )
        self.scaler = GradScaler(enabled=cfg["fp16"])
        total_steps = len(train_loader) * cfg["num_epochs"]
        def lr_lambda(current_step):
            if current_step < cfg["warmup_steps"]:
                return float(current_step) / float(max(1, cfg["warmup_steps"]))
            progress = float(current_step - cfg["warmup_steps"]) / float(max(1, total_steps - cfg["warmup_steps"]))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.best_joint_score = 0.0
        self.patience_counter = 0
        self.overfit_threshold = cfg.get("overfit_threshold", 0.10)

    def _train_one_epoch(self):
        self.model.train()
        total_loss_sum = 0.0
        intent_loss_sum = 0.0
        slot_loss_sum = 0.0
        correct_intent = 0
        total_intent = 0
        for batch in self.train_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            language_ids = batch["language"].to(self.device)
            intent_labels = batch["intent_labels"].to(self.device)
            slot_labels = batch["slot_labels"].to(self.device)
            self.optimizer.zero_grad()
            with autocast(enabled=self.cfg["fp16"]):
                out = self.model(input_ids, attention_mask, language_ids, intent_labels, slot_labels)
                loss = out["total_loss"]
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total_loss_sum += loss.item()
            intent_loss_sum += out["intent_loss"].item()
            slot_loss_sum += out["slot_loss"].item()
            preds = out["intent_logits"].argmax(-1)
            correct_intent += (preds == intent_labels).sum().item()
            total_intent += intent_labels.size(0)
        n = len(self.train_loader)
        train_intent_acc = correct_intent / max(total_intent, 1)
        return total_loss_sum / n, intent_loss_sum / n, slot_loss_sum / n, train_intent_acc

    def train(self):
        log_file = os.path.join(self.cfg["metrics_dir"], "training_log.jsonl")
        print("------------------------------------------------------------------------")
        print("Epoch | TrainLoss | TrainAcc | ValAcc | ValSlotF1 | Joint | Gap | Pat")
        print("------------------------------------------------------------------------")
        for epoch in range(1, self.cfg["num_epochs"] + 1):
            start_time = time.time()
            train_tloss, train_iloss, train_sloss, train_acc = self._train_one_epoch()
            epoch_time = time.time() - start_time
            log_entry = {
                "epoch": epoch,
                "train_total_loss": train_tloss,
                "train_intent_loss": train_iloss,
                "train_slot_loss": train_sloss,
                "train_intent_accuracy": train_acc,
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_time_s": epoch_time,
            }
            if self.evaluator_fn is not None:
                val_metrics = self.evaluator_fn(self.model, self.val_loader, self.device)
                val_acc = val_metrics["intent"]["accuracy"]
                val_slot_f1 = val_metrics["slot"]["span_f1"]
                joint_score = 0.5 * val_acc + 0.5 * val_slot_f1
                acc_gap = train_acc - val_acc
                log_entry.update({
                    "val_intent_accuracy": val_acc,
                    "val_intent_f1_macro": val_metrics["intent"]["f1_macro"],
                    "val_slot_span_f1": val_slot_f1,
                    "val_joint_score": joint_score,
                    "train_val_acc_gap": acc_gap,
                    "val_intent_acc_en": val_metrics.get("intent_en", {}).get("accuracy", 0),
                    "val_intent_acc_ta": val_metrics.get("intent_ta", {}).get("accuracy", 0),
                    "val_slot_f1_en": val_metrics.get("slot_en", {}).get("span_f1", 0),
                    "val_slot_f1_ta": val_metrics.get("slot_ta", {}).get("span_f1", 0),
                })
                new_best = ""
                if joint_score > self.best_joint_score:
                    new_best = " *"
                    self.best_joint_score = joint_score
                    self.patience_counter = 0
                    self._save_checkpoint()
                else:
                    self.patience_counter += 1
                print(f"{epoch:>5} | {train_tloss:>9.4f} | {train_acc:>8.4f} | {val_acc:>6.4f} | {val_slot_f1:>9.4f} | {joint_score:>5.4f} | {acc_gap:+.3f} | {self.patience_counter}/{self.cfg['early_stopping_patience']}{new_best}")
                if new_best:
                    print(f"       EN: intent={log_entry['val_intent_acc_en']:.4f} slot={log_entry['val_slot_f1_en']:.4f} TA: intent={log_entry['val_intent_acc_ta']:.4f} slot={log_entry['val_slot_f1_ta']:.4f}")
                stop_reason = None
                if self.patience_counter >= self.cfg["early_stopping_patience"]:
                    stop_reason = f"No improvement for {self.cfg['early_stopping_patience']} epochs"
                elif acc_gap > self.overfit_threshold:
                    stop_reason = f"Overfitting detected"
                if stop_reason:
                    print("------------------------------------------------------------------------")
                    print(f"Early stop at epoch {epoch}: {stop_reason}")
                    print("------------------------------------------------------------------------")
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_entry) + "\n")
                    break
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        print("------------------------------------------------------------------------")
        print(f"Training complete. Best joint score: {self.best_joint_score:.4f}")
        print("------------------------------------------------------------------------")

    def _save_checkpoint(self):
        os.makedirs(self.cfg["output_model_dir"], exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(self.cfg["output_model_dir"], "weights.pt"))
        torch.save(self.cfg, os.path.join(self.cfg["output_model_dir"], "config.pt"))
