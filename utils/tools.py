"""Learning-rate schedules and validation checkpoint selection."""

import os
from tempfile import NamedTemporaryFile

import torch
from torch import optim


def get_lr_scheduler(optimizer, train_epochs, warmup_epochs=0, lradj="type1"):
    schedulers = []
    milestones = []
    if warmup_epochs:
        def warmup_factor(epoch):
            return 10.0 ** (epoch - warmup_epochs)

        schedulers.append(optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_factor))
        milestones.append(warmup_epochs)

    if lradj == "type1":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, train_epochs - warmup_epochs, eta_min=1e-5
        )
    elif lradj == "type2":
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)
    else:
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[2, 4, 6, 8, 10, 15, 20], gamma=0.5
        )
    schedulers.append(scheduler)
    return optim.lr_scheduler.SequentialLR(optimizer, schedulers, milestones)


def atomic_write(path, write):
    """Publish a complete file, even if writing fails partway through."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary_path = file.name
    try:
        write(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


class EarlyStopping:
    def __init__(self, patience, path):
        self.patience = patience
        self.path = path
        self.best_loss = float("inf")
        self.counter = 0

    def update(self, loss, model):
        if loss <= self.best_loss:
            print(f"Saving checkpoint (validation loss {self.best_loss:.7f} -> {loss:.7f})")
            atomic_write(self.path, lambda filename: torch.save(model.state_dict(), filename))
            self.best_loss = loss
            self.counter = 0
            return False
        self.counter += 1
        return 0 <= self.patience <= self.counter
