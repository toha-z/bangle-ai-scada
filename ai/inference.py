import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Union

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DEFAULT_MODEL_PATH = Path("models") / "defect_resnet18.pth"


@dataclass
class Prediction:
    label: str
    confidence: float
    is_defect: bool
    inference_ms: float
    probabilities: Dict[str, float]


class DefectClassifier:
    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH, device: str = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
        self.class_names = checkpoint["class_names"]

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # Warm up CUDA kernels so first-frame latency is accurate
        if self.device.type == "cuda":
            dummy = torch.zeros((1, 3, 224, 224), device=self.device)
            with torch.no_grad():
                _ = self.model(dummy)
            torch.cuda.synchronize()

    @torch.no_grad()
    def predict(self, image_source: Union[str, Path, Image.Image]) -> Prediction:
        if isinstance(image_source, (str, Path)):
            img = Image.open(image_source).convert("RGB")
        else:
            img = image_source.convert("RGB")

        tensor = self.transform(img).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        logits = self.model(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        label = self.class_names[best_idx]
        confidence = float(probs[best_idx])

        return Prediction(
            label=label,
            confidence=confidence,
            is_defect=(label.lower() != "good"),
            inference_ms=elapsed_ms,
            probabilities={name: float(p) for name, p in zip(self.class_names, probs)},
        )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ai/inference.py <image_path>")
        sys.exit(1)

    clf = DefectClassifier()
    res = clf.predict(sys.argv[1])
    print(f"Label: {res.label} ({res.confidence * 100:.2f}%) | Defect: {res.is_defect} | {res.inference_ms:.2f} ms")