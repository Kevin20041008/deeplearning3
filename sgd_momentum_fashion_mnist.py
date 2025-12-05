# sgd_momentum_fashion_mnist.py
import math
import random
import argparse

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


def he_init(model: nn.Module):
    """He(Kaiming) 初始化，适合 ReLU 网络"""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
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


# 学习率调度器：固定 / Warmup + Cosine
def build_scheduler(optimizer, epochs: int, warmup_epochs: int, min_lr: float, schedule: str):
    schedule = schedule.lower()
    if schedule == "fixed":
        return None

    assert schedule == "warmup_cosine", "schedule 目前只支持 fixed / warmup_cosine"

    base_lr = optimizer.param_groups[0]["lr"]

    def lr_lambda(epoch: int):
        # epoch 从 0 开始
        if warmup_epochs > 0 and epoch < warmup_epochs:
            # 线性 warmup：0 -> 1
            return (epoch + 1) / warmup_epochs

        # warmup 之后做 cosine 衰减
        progress = (epoch - warmup_epochs + 1) / max(1, (epochs - warmup_epochs))
        min_ratio = min_lr / base_lr
        return min_ratio + 0.5 * (1 + math.cos(math.pi * progress)) * (1 - min_ratio)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# Train / Eval
@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy(logits, y) * bs
        n += bs
    return total_loss / n, total_acc / n


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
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
    return total_loss / n, total_acc / n


def plot_curves(history, out_prefix: str):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # loss 曲线
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["test_loss"], label="test loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loss.png", dpi=160)
    plt.close()

    # error 曲线
    plt.figure()
    plt.plot(epochs, history["train_error"], label="train error")
    plt.plot(epochs, history["test_error"], label="test error")
    plt.xlabel("epoch")
    plt.ylabel("error (=1-acc)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_error.png", dpi=160)
    plt.close()

    # 学习率曲线（可选）
    plt.figure()
    plt.plot(epochs, history["lr"], label="lr")
    plt.xlabel("epoch")
    plt.ylabel("learning rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_lr.png", dpi=160)
    plt.close()


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64, help="用 -1 表示 full batch")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--nesterov", action="store_true")
    parser.add_argument("--schedule", type=str, default="warmup_cosine",
                        choices=["fixed", "warmup_cosine"])
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_prefix", type=str, default="sgd_momentum")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fashion-MNIST 预处理
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    train_set = datasets.FashionMNIST(root=args.data_dir, train=True, download=True, transform=tfm)
    test_set = datasets.FashionMNIST(root=args.data_dir, train=False, download=True, transform=tfm)

    if args.batch_size == -1:
        bs = len(train_set)
        shuffle = False
    else:
        bs = args.batch_size
        shuffle = True

    train_loader = DataLoader(train_set, batch_size=bs, shuffle=shuffle,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False,
                             num_workers=2, pin_memory=True)

    # 模型 + He 初始化
    model = Model().to(device)     
    he_init(model)

    criterion = nn.CrossEntropyLoss()

    # SGD + Momentum (+ Nesterov)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=args.nesterov and (args.momentum > 0),
    )

    scheduler = build_scheduler(
        optimizer=optimizer,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        schedule=args.schedule,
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
        else:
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
    torch.save(
        {"args": vars(args), "state_dict": model.state_dict(), "history": history},
        f"{args.out_prefix}.pt",
    )
    print(f"Saved: {args.out_prefix}_loss.png, {args.out_prefix}_error.png, "
          f"{args.out_prefix}_lr.png, {args.out_prefix}.pt")


if __name__ == "__main__":
    main()
