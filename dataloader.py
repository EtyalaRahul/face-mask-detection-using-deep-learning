# dataloader.py
import os
import json
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
from config import DATA_DIR, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, MODELS_DIR

def get_transforms(img_size=IMG_SIZE):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])
    return train_tf, val_tf

def create_dataloaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE, val_pct=0.15, test_pct=0.15):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"DATA_DIR not found: {data_dir}")
    print(f"[dataloader] DATA_DIR = {data_dir}")
    print("[dataloader] Classes found (subfolders):")
    for name in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, name)
        if os.path.isdir(p):
            print("  -", name)

    train_tf, val_tf = get_transforms()
    dataset = datasets.ImageFolder(root=data_dir, transform=train_tf)
    class_to_idx = dataset.class_to_idx
    print("[dataloader] class_to_idx:", class_to_idx)

    total = len(dataset)
    test_len = int(total * test_pct)
    val_len = int(total * val_pct)
    train_len = total - val_len - test_len
    if train_len <= 0:
        raise ValueError(f"Not enough images for splits. total={total}, train_len={train_len}")

    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val_len, test_len])

    val_ds.dataset.transform = val_tf
    test_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    os.makedirs(MODELS_DIR, exist_ok=True)
    mapping_path = os.path.join(MODELS_DIR, "class_to_idx.json")
    with open(mapping_path, "w") as f:
        json.dump(class_to_idx, f)
    print(f"[dataloader] Saved class_to_idx to {mapping_path}")

    return train_loader, val_loader, test_loader, class_to_idx

if __name__ == "__main__":
    create_dataloaders()
