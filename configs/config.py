import torch
from torch import nn


class ConfigTrain:
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    loss_func: nn.Module = nn.CrossEntropyLoss()
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    epochs: int = 10
    
class ConfigPrepareData:
    data_path: str = "data"
    image_size: tuple[int, int] = (224, 224)
    random_rotation: int = 15
    batch_size: int = 128
    num_workers: int = 4
    
class ConfigModel:
    model_path: str = "output/weights/cnn_model.pth"
    save_checkpoint: bool = True
    checkpoint_dir: str = "output/checkpoints"
    checkpoint_interval: int = 5
    save_training_history: bool = True
    history_path: str = "output/training_history.json"