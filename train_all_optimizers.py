# train_all_optimizers.py
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import json
import torch
import torch.nn as nn
from torch import optim
import multiprocessing

from config import DEVICE, NUM_EPOCHS, OPTIMIZERS, MODELS_DIR, HIST_DIR, RESULTS_JSON
from dataloader import create_dataloaders
from model import get_model_by_arch
from utils import calc_accuracy, save_history, save_results

ARCHS = ["ANN", "CNN"]

def get_optimizer(cfg, params):
    t = cfg.get("type", "SGD")
    if t == "SGD":
        return optim.SGD(params, lr=cfg.get("lr", 1e-2), momentum=cfg.get("momentum", 0.9))
    if t == "Adam":
        return optim.Adam(params, lr=cfg.get("lr", 1e-3))
    if t == "RMSprop":
        return optim.RMSprop(params, lr=cfg.get("lr", 1e-3))
    if t == "Adagrad":
        return optim.Adagrad(params, lr=cfg.get("lr", 1e-2))
    raise ValueError(f"Unknown optimizer: {t}")

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    n = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        bs = imgs.size(0)
        running_loss += loss.item() * bs
        running_acc += calc_accuracy(outputs.detach().cpu(), labels.detach().cpu()) * bs
        n += bs
    return (running_loss / n) if n>0 else 0.0, (running_acc / n) if n>0 else 0.0

def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    n = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            bs = imgs.size(0)
            running_loss += loss.item() * bs
            running_acc += calc_accuracy(outputs.cpu(), labels.cpu()) * bs
            n += bs
    return (running_loss / n) if n>0 else 0.0, (running_acc / n) if n>0 else 0.0

def run_training():
    train_loader, val_loader, test_loader, class_to_idx = create_dataloaders()
    results_summary = {}

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(HIST_DIR, exist_ok=True)

    for arch in ARCHS:
        arch_results = {}
        for opt_name, cfg in OPTIMIZERS.items():
            print(f"\n>>> Training ARCH={arch} OPT={opt_name}")
            model = get_model_by_arch(arch, num_classes=len(class_to_idx))
            model.to(DEVICE)
            optimizer = get_optimizer(cfg, model.parameters())
            criterion = nn.CrossEntropyLoss()

            history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
            best_val_acc = 0.0
            best_epoch = -1

            for epoch in range(1, NUM_EPOCHS+1):
                t0 = time.time()
                train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
                val_loss, val_acc = eval_one_epoch(model, val_loader, criterion, DEVICE)

                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                print(f"[{arch}/{opt_name}] Epoch {epoch}/{NUM_EPOCHS} train_acc={train_acc:.4f} val_acc={val_acc:.4f} time={(time.time()-t0):.1f}s")

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_epoch = epoch
                    ckpt_path = os.path.join(MODELS_DIR, f"best_{arch}_{opt_name}.pt")
                    torch.save({
                        "model_state": model.state_dict(),
                        "class_to_idx": class_to_idx,
                        "epoch": epoch
                    }, ckpt_path)

            hist_path = os.path.join(HIST_DIR, f"{arch}_{opt_name}_history.json")
            save_history(history, hist_path)

            best_ckpt = os.path.join(MODELS_DIR, f"best_{arch}_{opt_name}.pt")
            if os.path.exists(best_ckpt):
                ck = torch.load(best_ckpt, map_location=DEVICE)
                model.load_state_dict(ck["model_state"])
            test_loss, test_acc = eval_one_epoch(model, test_loader, criterion, DEVICE)
            print(f"[{arch}/{opt_name}] BEST val_acc={best_val_acc:.4f} epoch={best_epoch} test_acc={test_acc:.4f}")

            arch_results[opt_name] = {
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "test_acc": test_acc,
                "history_path": hist_path,
                "model_path": best_ckpt if os.path.exists(best_ckpt) else None
            }

        results_summary[arch] = arch_results

    save_results(results_summary, RESULTS_JSON)
    print(f"Saved results summary to {RESULTS_JSON}")

if __name__ == "__main__":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    run_training()
