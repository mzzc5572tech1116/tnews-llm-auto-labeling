import json
from typing import Dict, List


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def accuracy(items: List[Dict]) -> float:
    if not items:
        return 0.0
    correct = 0
    total = 0
    for item in items:
        gold_label = item.get("label_desc") or item.get("label")
        predicted_label = item.get("predicted_label")
        if not gold_label or not predicted_label:
            continue
        total += 1
        if gold_label == predicted_label:
            correct += 1
    return correct / total if total else 0.0
