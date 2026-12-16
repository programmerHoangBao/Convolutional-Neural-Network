import os
import json
import torch
from torch import nn
from torch.optim import Optimizer


class ModelService:
    @staticmethod
    def save_model(
        model: nn.Module,
        file_path: str
    ) -> None:
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(
            model.state_dict(),
            file_path
        )

    @staticmethod
    def load_model(
        model: nn.Module,
        file_path: str,
        device: torch.device
    ) -> nn.Module:
        state_dict = torch.load(
            file_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.to(device)

        return model
    
    @staticmethod
    def save_checkpoint(
        model: nn.Module,
        optimizer: Optimizer,
        epoch: int,
        file_path: str,
        labels: list[str]
    ) -> None:
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "labels": labels
        }

        torch.save(checkpoint, file_path)
        
    @staticmethod
    def save_training_history(
        history: list[dict],
        file_path: str
    ) -> None:
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                history,
                file,
                indent=4,
                ensure_ascii=False
            )