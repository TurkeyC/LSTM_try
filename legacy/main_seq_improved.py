import os
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wav_loader import MyDataset  # assumes existing file provides mfcc_size
import parameter as p
from network_gru import GRU
from network import LSTM


@dataclass
class TrainConfig:
    arch: Literal["gru", "lstm"] = "gru"
    batch_size: int = p.batch_size
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.0
    clip_grad: float = 5.0
    dropout: float = 0.3
    use_attention: bool = True
    use_pack: bool = True
    save_dir: str = "./model/seq_improved"
    log_dir: str = "./record"
    seed: int = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_loaders(batch_size: int):
    train_data = MyDataset("./train/", p.n_mfcc)
    test_data = MyDataset("./test/", p.n_mfcc)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def build_model(cfg: TrainConfig):
    common_kwargs = dict(
        input_size=p.input_size,
        hidden_size=p.hidden_size,
        num_layer=p.num_layer,
        num_class=p.num_class,
        device=p.device,
        dropout=cfg.dropout,
        use_attention=cfg.use_attention,
        use_pack=cfg.use_pack,
    )
    if cfg.arch == "gru":
        return GRU(**common_kwargs)
    if cfg.arch == "lstm":
        return LSTM(**common_kwargs)
    raise ValueError(f"Unsupported arch: {cfg.arch}")


def train_and_eval(cfg: TrainConfig):
    set_seed(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_path = os.path.join(cfg.log_dir, f"seq_improved_{cfg.arch}.csv")

    train_loader, test_loader = build_loaders(cfg.batch_size)
    model = build_model(cfg).to(p.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, verbose=True)

    best_acc = 0.0
    records = ["epoch,train_loss,test_loss,accuracy,lr"]

    for epoch in range(cfg.epochs):
        model.train()
        train_losses = []
        for mfcc, label, mfcc_size in train_loader:
            # mfcc shape [B,1,n_mfcc,T]; convert to [B,T,n_mfcc]
            mfcc = mfcc.squeeze(1).transpose(1, 2).to(p.device)
            label = torch.tensor(label, device=p.device)
            lengths = torch.tensor(mfcc_size, device=p.device)

            logits = model(mfcc, lengths=lengths)
            loss = criterion(logits, label)
            optimizer.zero_grad()
            loss.backward()
            if cfg.clip_grad:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss_mean = float(np.mean(train_losses)) if train_losses else 0.0

        # evaluation
        model.eval()
        test_losses = []
        correct = 0
        total = 0
        with torch.no_grad():
            for mfcc, label, mfcc_size in test_loader:
                mfcc = mfcc.squeeze(1).transpose(1, 2).to(p.device)
                label = torch.tensor(label, device=p.device)
                lengths = torch.tensor(mfcc_size, device=p.device)
                logits = model(mfcc, lengths=lengths)
                loss = criterion(logits, label)
                test_losses.append(loss.item())
                preds = torch.argmax(logits, dim=1)
                total += label.size(0)
                correct += (preds == label).sum().item()

        test_loss_mean = float(np.mean(test_losses)) if test_losses else 0.0
        acc = correct / total if total else 0.0
        scheduler.step(test_loss_mean)
        lr_current = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch}/{cfg.epochs} | Train {train_loss_mean:.4f} | Test {test_loss_mean:.4f} | Acc {acc*100:.2f}% | LR {lr_current:.5f}"
        )
        records.append(
            f"{epoch},{train_loss_mean:.6f},{test_loss_mean:.6f},{acc:.6f},{lr_current:.6f}"
        )

        # save best
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "acc": acc,
                    "config": cfg.__dict__,
                },
                os.path.join(cfg.save_dir, f"best_{cfg.arch}.pt"),
            )

    # final log
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(records))
    print(f"Best accuracy: {best_acc*100:.2f}%")
    return best_acc


if __name__ == "__main__":
    # basic CLI via env vars (optional quick override)
    arch = os.environ.get("ARCH", "gru")
    cfg = TrainConfig(arch=arch)
    train_and_eval(cfg)
