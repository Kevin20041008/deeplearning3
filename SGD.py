# sgd_fashion_mnist.py
import math
import random
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def init_weights(model: nn.Module, init: str = "he", gaussian_std: float = 0.01):
    """
    init: 'gaussian' | 'xavier' | 'he'
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init == "gaussian":
                nn.init.normal_(m.weight, mean=0.0, std=gaussian_std)
            elif init == "xavier":
                nn.init.xavier_normal_(m.weight)
            elif init == "he":
                # Kaiming = He（适合 ReLU）
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Unknown init: {init}")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


# LR Schedulers
def build_scheduler(optimizer, schedule: str, epochs: int, warmup_epochs: int, min_lr: float):
    """
    schedule:
      - fixed
      - exp
      - step
      - poly
      - linear
      - cosine
      - warmup_cosine
    """
    schedule = schedule.lower()

    if schedule == "fixed":
        return None

    if schedule == "exp":
        # 每个 epoch 乘一个 gamma（你可以改大/改小）
        return optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)

    if schedule == "step":
        # 分段衰减：到达里程碑时乘 gamma
        milestones = [int(epochs * 0.5), int(epochs * 0.75)]
        return optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    base_lrs = [pg["lr"] for pg in optimizer.param_groups]
    # 简单起见用“按 epoch”的 lambda（够用、可画图、好对比）
    def lr_lambda(epoch: int):
        # epoch 从 0 开始
        if schedule == "poly":
            power = 2.0
            t = (epoch + 1) / epochs
            return max((1 - t) ** power, min_lr / base_lrs[0])

        if schedule == "linear":
            t = (epoch + 1) / epochs
            return max(1 - t, min_lr / base_lrs[0])

        if schedule == "cosine":
            t = (epoch + 1) / epochs
            # 从 1 下降到 min_lr/base_lr
            min_ratio = min_lr / base_lrs[0]
            return min_ratio + 0.5 * (1 + math.cos(math.pi * t)) * (1 - min_ratio)

        if schedule == "warmup_cosine":
            if warmup_epochs <= 0:
                # 退化成普通 cosine
                t = (epoch + 1) / epochs
                min_ratio = min_lr / base_lrs[0]
                return min_ratio + 0.5 * (1 + math.cos(math.pi * t)) * (1 - min_ratio)

            if epoch < warmup_epochs:
                # 线性 warmup: 0 -> 1
                return (epoch + 1) / warmup_epochs

            # warmup 后做 cosine
            # 进度 0..1
            progress = (epoch - warmup_epochs + 1) / max(1, (epochs - warmup_epochs))
            min_ratio = min_lr / base_lrs[0]
            return min_ratio + 0.5 * (1 + math.cos(math.pi * progress)) * (1 - min_ratio)

        raise ValueError(f"Unknown schedule: {schedule}")

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# ---------------------------
# Train / Eval
# ---------------------------
@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n += bs
    avg_loss = total_loss / n
    avg_acc = total_acc / n
    return avg_loss, avg_acc


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n += bs

    avg_loss = total_loss / n
    avg_acc = total_acc / n
    return avg_loss, avg_acc


def plot_curves(history, out_prefix: str):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["test_loss"], label="test loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loss.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_error"], label="train error")
    plt.plot(epochs, history["test_error"], label="test error")
    plt.xlabel("epoch")
    plt.ylabel("error (=1-acc)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_error.png", dpi=160)
    plt.close()


# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64, help="use -1 for full batch")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.0)  # 纯 SGD 就设 0
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--nesterov", action="store_true")
    parser.add_argument("--init", type=str, default="he", choices=["gaussian", "xavier", "he"])
    parser.add_argument("--schedule", type=str, default="fixed",
                        choices=["fixed", "exp", "step", "poly", "linear", "cosine", "warmup_cosine"])
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_prefix", type=str, default="sgd_run")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),  # Fashion-MNIST 常用均值方差
    ])

    train_set = datasets.FashionMNIST(root=args.data_dir, train=True, download=True, transform=tfm)
    test_set = datasets.FashionMNIST(root=args.data_dir, train=False, download=True, transform=tfm)

    if args.batch_size == -1:
        bs = len(train_set)  # full batch
        shuffle = False
    else:
        bs = args.batch_size
        shuffle = True

    train_loader = DataLoader(train_set, batch_size=bs, shuffle=shuffle, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

    model = Model().to(device)  
    init_weights(model, init=args.init)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=args.nesterov if args.momentum > 0 else False,
    )

    scheduler = build_scheduler(
        optimizer=optimizer,
        schedule=args.schedule,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
    )

    history = {
        "train_loss": [],
        "test_loss": [],
        "train_error": [],
        "test_error": [],
        "lr": [],
    }

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, device, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)

        if scheduler is not None:
            scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_error"].append(1 - train_acc)
        history["test_error"].append(1 - test_acc)
        history["lr"].append(cur_lr)

        print(f"[{epoch+1:03d}/{args.epochs}] "
              f"lr={cur_lr:.6f} "
              f"train_loss={train_loss:.4f} train_err={1-train_acc:.4f} "
              f"test_loss={test_loss:.4f} test_err={1-test_acc:.4f}")

    plot_curves(history, args.out_prefix)

    torch.save({"args": vars(args), "state_dict": model.state_dict(), "history": history},
               f"{args.out_prefix}.pt")
    print(f"Saved: {args.out_prefix}_loss.png, {args.out_prefix}_error.png, {args.out_prefix}.pt")


if __name__ == "__main__":
    main()
