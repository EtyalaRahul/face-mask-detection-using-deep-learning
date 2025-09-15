# utils.py
import json
import os
import torch

def calc_accuracy(output, target):
    preds = torch.argmax(output, dim=1)
    return (preds == target).float().mean().item()

def save_history(hist, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(hist, f, indent=2)

def load_history(path):
    with open(path, "r") as f:
        return json.load(f)

def save_results(results_dict, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results_dict, f, indent=2)
