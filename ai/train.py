import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

DATA_DIR = Path("data")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
MODEL_PATH = MODELS_DIR / "defect_resnet18.pth"

BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-3
SEED = 42


class DatasetSplit(Dataset):
    """Applies separate transforms to train and validation subsets."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(targets, val_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    train_idx, val_idx = [], []

    for cls_id in np.unique(targets):
        cls_indices = np.where(targets == cls_id)[0]
        rng.shuffle(cls_indices)
        cut = int(len(cls_indices) * (1.0 - val_ratio))
        train_idx.extend(cls_indices[:cut].tolist())
        val_idx.extend(cls_indices[cut:].tolist())

    return train_idx, val_idx


def build_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def format_report(cm, class_names):
    header = f"{'Class':<16} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}"
    lines = [header, "-" * len(header)]

    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        lines.append(f"{name:<16} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {support:>10d}")

    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    lines.append("-" * len(header))
    lines.append(f"{'Overall Acc':<16} {'':>10} {'':>10} {acc:>10.4f} {total:>10d}")
    return "\n".join(lines)


def save_plots(history, cm, class_names):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [x * 100 for x in history["train_acc"]], label="Train")
    ax2.plot(epochs, [x * 100 for x in history["val_acc"]], label="Validation")
    ax2.set_title("Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_title("Validation Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()


def train():
    set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_info = f" ({torch.cuda.get_device_name(0)})" if use_amp else ""
    print(f"Device: {device}{gpu_info}", flush=True)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    base_ds = datasets.ImageFolder(root=DATA_DIR)
    class_names = base_ds.classes
    print(f"Classes ({len(class_names)}): {class_names} | Samples: {len(base_ds)}", flush=True)

    train_idx, val_idx = stratified_split(base_ds.targets, val_ratio=0.2, seed=SEED)
    train_ds = DatasetSplit(Subset(base_ds, train_idx), transform=train_tf)
    val_ds = DatasetSplit(Subset(base_ds, val_idx), transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=use_amp,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=use_amp,
        persistent_workers=True,
    )

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_weights = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    t0 = time.time()
    num_batches = len(train_loader)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_correct, seen = 0.0, 0, 0

        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = x.size(0)
            tr_loss += loss.item() * batch_n
            tr_correct += (logits.argmax(dim=1) == y).sum().item()
            seen += batch_n

            if step % 20 == 0 or step == num_batches:
                print(
                    f"\r[{epoch:02d}/{EPOCHS:02d}] batch {step}/{num_batches} "
                    f"loss={tr_loss / seen:.4f}",
                    end="",
                    flush=True,
                )

        scheduler.step()

        model.eval()
        va_loss, va_correct = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                va_loss += loss.item() * x.size(0)
                va_correct += (logits.argmax(dim=1) == y).sum().item()

        tr_loss /= len(train_ds)
        tr_acc = tr_correct / len(train_ds)
        va_loss /= len(val_ds)
        va_acc = va_correct / len(val_ds)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(
            f"\r[{epoch:02d}/{EPOCHS:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}        ",
            flush=True,
        )

        if va_acc >= best_acc:
            best_acc = va_acc
            best_weights = copy.deepcopy(model.state_dict())

    elapsed = time.time() - t0
    print(f"Training finished in {elapsed:.1f}s. Best val_acc: {best_acc * 100:.2f}%", flush=True)

    model.load_state_dict(best_weights)
    torch.save(
        {
            "arch": "resnet18",
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "best_val_acc": best_acc,
        },
        MODEL_PATH,
    )

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                preds = model(x).argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(y.tolist())

    cm = build_confusion_matrix(y_true, y_pred, len(class_names))
    report = format_report(cm, class_names)
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    metrics = {
        "architecture": "resnet18",
        "best_val_accuracy_pct": round(best_acc * 100, 2),
        "epochs": EPOCHS,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "classes": class_names,
        "training_time_sec": round(elapsed, 1),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    save_plots(history, cm, class_names)
    print(f"Saved weights to {MODEL_PATH} and metrics to {RESULTS_DIR}/", flush=True)


if __name__ == "__main__":
    train()