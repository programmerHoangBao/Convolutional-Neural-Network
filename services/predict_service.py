from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from models.cnn_model import CNNModel


class PredictService:
    SUPPORTED_EXTENSIONS = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    def __init__(
        self,
        model: CNNModel,
        labels: list[str],
        device: torch.device,
        transform: transforms.Compose
    ):
        self.model = model.to(device)
        self.model.eval()

        self.labels = labels
        self.device = device
        self.transform = transform

    def predict_image(self, image_path: str) -> dict:
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if image_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format: {image_path.suffix}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image)

        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():
            outputs = self.model(image_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        class_index = predicted.item()

        return {
            "image_path": str(image_path),
            "predicted_class": self.labels[class_index],
            "class_index": class_index,
            "confidence": confidence.item()
        }

    def predict_folder(
        self,
        folder_path: str,
        recursive: bool = False
    ) -> list[dict]:
        folder_path = Path(folder_path)

        if not folder_path.is_dir():
            raise NotADirectoryError(
                f"Folder not found: {folder_path}"
            )

        if recursive:
            image_paths = [
                path for path in folder_path.rglob("*")
                if path.is_file()
                and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ]
        else:
            image_paths = [
                path for path in folder_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ]

        image_paths.sort()

        if not image_paths:
            return []

        results = []

        for image_path in image_paths:
            try:
                result = self.predict_image(str(image_path))
                results.append(result)

            except Exception as error:
                results.append({
                    "image_path": str(image_path),
                    "error": str(error)
                })

        return results