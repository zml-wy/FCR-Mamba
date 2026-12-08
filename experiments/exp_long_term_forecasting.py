"""Train, select by validation loss, and evaluate forecasting checkpoints."""

import json
import math
from itertools import islice
from pathlib import Path

import torch
from torch import nn, optim

from data_provider.data_factory import data_provider
from experiments.exp_basic import Exp_Basic
from utils.metrics import ForecastMetrics
from utils.tools import EarlyStopping, atomic_write, get_lr_scheduler


class Exp_Long_Term_Forecast(Exp_Basic):
    def _checkpoint_path(self, setting):
        return Path(self.args.checkpoints) / setting / "checkpoint.pth"

    def _forward_batch(self, batch):
        inputs, targets, input_marks, _ = batch
        inputs = inputs.to(self.device, dtype=torch.float32)
        targets = targets[:, -self.args.pred_len:].to(self.device, dtype=torch.float32)
        marks = input_marks.to(self.device, dtype=torch.float32) if self.args.use_mark else None
        with torch.autocast(device_type=self.device.type, enabled=self.args.use_amp):
            forecasts = self.model(inputs, marks, None, None)
        return forecasts[:, -self.args.pred_len:].float(), targets

    @staticmethod
    def _target_variables(values, dataset):
        if dataset.target_index is None:
            return values
        return values[..., dataset.target_index:dataset.target_index + 1]

    def _loss(self, batch, dataset):
        forecasts, targets = self._forward_batch(batch)
        return nn.functional.mse_loss(
            self._target_variables(forecasts, dataset), self._target_variables(targets, dataset)
        )

    @torch.no_grad()
    def vali(self, dataset, loader):
        self.model.eval()
        total_loss = 0.0
        samples = 0
        for batch in islice(loader, self.args.max_eval_batches or None):
            batch_size = len(batch[0])
            total_loss += self._loss(batch, dataset).item() * batch_size
            samples += batch_size
        return total_loss / samples

    def train(self, setting):
        args = self.args
        train_data, train_loader = data_provider(args, "train")
        valid_data, valid_loader = data_provider(args, "val")
        test_data, test_loader = data_provider(args, "test")

        optimizer = optim.AdamW(
            self.model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.05
        )
        scheduler = get_lr_scheduler(optimizer, args.train_epochs, args.warmup_epochs, args.lradj)
        amp_scaler = torch.cuda.amp.GradScaler() if args.use_amp else None
        early_stopping = EarlyStopping(args.patience, self._checkpoint_path(setting))
        for epoch in range(1, args.train_epochs + 1):
            self.model.train()
            train_loss = 0.0
            batches = 0
            for batches, batch in enumerate(islice(train_loader, args.max_train_batches or None), 1):
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(batch, train_data)
                train_loss += loss.item()
                if amp_scaler is not None:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            valid_loss = self.vali(valid_data, valid_loader)
            test_loss = self.vali(test_data, test_loader)
            rate = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch}/{args.train_epochs} | steps: {batches} | lr: {rate:.6g} | "
                f"train: {train_loss / batches:.7f} | val: {valid_loss:.7f} | test: {test_loss:.7f}",
                flush=True,
            )
            if not math.isfinite(valid_loss):
                raise RuntimeError("Non-finite validation loss. Check the data and configuration.")
            if early_stopping.update(valid_loss, self.model):
                print("Early stopping", flush=True)
                break
            scheduler.step()

    @torch.no_grad()
    def test(self, setting):
        checkpoint = self._checkpoint_path(setting)
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model.eval()
        dataset, loader = data_provider(self.args, "test")
        accumulator = ForecastMetrics()
        for batch in islice(loader, self.args.max_eval_batches or None):
            forecasts, targets = (value.cpu().numpy() for value in self._forward_batch(batch))
            if self.args.inverse and dataset.scale:
                forecasts = dataset.inverse_transform(forecasts)
                targets = dataset.inverse_transform(targets)
            accumulator.update(
                self._target_variables(forecasts, dataset), self._target_variables(targets, dataset)
            )

        metrics = accumulator.compute()
        if not all(math.isfinite(value) for value in metrics.values()):
            raise RuntimeError("Non-finite test metrics. Check the data and checkpoint.")
        print(f"mse:{metrics['mse']:.10g}, mae:{metrics['mae']:.10g}")
        record = {"setting": setting, "metrics": metrics, "configuration": vars(self.args)}
        path = Path(self.args.results_dir) / f"{setting}.json"
        contents = json.dumps(record, indent=2, default=str, allow_nan=False) + "\n"
        atomic_write(path, lambda filename: Path(filename).write_text(contents, encoding="utf-8"))
        print(f"Metrics saved to {path}")
        return metrics
