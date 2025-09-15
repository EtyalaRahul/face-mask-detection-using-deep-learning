# inference.py
import os
import json
import torch
from PIL import Image
from torchvision import transforms
from model import get_model_by_arch
from config import MODELS_DIR, IMG_SIZE, DEVICE

def load_class_map():
    mapping_path = os.path.join(MODELS_DIR, "class_to_idx.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError("class_to_idx.json not found. Run training first.")
    with open(mapping_path, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {str(v): k for k, v in class_to_idx.items()}
    return idx_to_class

def get_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    ])

def load_model(arch, opt_name):
    path = os.path.join(MODELS_DIR, f"best_{arch}_{opt_name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ck = torch.load(path, map_location=DEVICE)
    num_classes = len(ck.get("class_to_idx", {})) or 3
    model = get_model_by_arch(arch, num_classes=num_classes)
    model.load_state_dict(ck["model_state"])
    model.to(DEVICE)
    model.eval()
    return model

def predict_image(model, pil_image):
    tf = get_transform()
    x = tf(pil_image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(logits.argmax(dim=1).cpu().item())
    return pred_idx, probs
