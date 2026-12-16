import os
import logging

import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader

from models.cnn_model import CNNModel

from services.model_service import ModelService

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class TrainService:
    def __init__(
        self,
        model: CNNModel,
        loader_train: DataLoader,
        loader_test: DataLoader,
        device: torch.device,
        loss_func: nn.Module,
        learning_rate: float,
        momentum: float,
        weight_decay: float,
        labels: list[str]
    ):
        self.model = model
        self.loader_train = loader_train
        self.loader_test = loader_test
        self.device = device
        self.loss_func = loss_func
        self.learning_rate=learning_rate
        self.momentum=momentum
        self.weight_decay=weight_decay
        self.labels = labels
        self.optimizer = torch.optim.SGD(
            model.parameters(), 
            lr=learning_rate, 
            momentum=momentum, 
            weight_decay=weight_decay
        )
        
    def train_epoch(
        self,
        epoch: int, 
        reporting_steps: int = 60
    ):
        self.model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(self.loader_train):
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)

            loss = self.loss_func(outputs, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            
        if i % reporting_steps == reporting_steps - 1:
            logger.info(
                f"Epoch {epoch} step {i} "
                f"ave_loss = {running_loss / reporting_steps:.4f}"
            )
            running_loss = 0.0
            
    def test_epoch(
        self,
        epoch: int
    ) -> tuple[list, list]:
        ytrue = []
        ypred = []
        with torch.no_grad():
            self.model.eval()
        
            for i, (images, labels) in enumerate(self.loader_test):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                ytrue += list(labels.cpu().numpy())
                ypred += list(predicted.cpu().numpy())
            logger.info(
                f"Epoch {epoch}: Testing completed with {len(ytrue)} samples."
            )
            return ypred, ytrue
    
    def train_model(
        self,
        epochs: int,
        reporting_steps: int = 60,
        save_checkpoint: bool = False,
        checkpoint_dir: str = "checkpoints",
        checkpoint_interval: int = 5,
        save_training_history: bool = False,
        history_path: str = "results/training_history.json"
    ):
        logger.info("=" * 50 + "Training Model" + "=" * 50)

        if save_checkpoint and checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be greater than 0")

        training_history = []

        for epoch in range(epochs):
            current_epoch = epoch + 1

            logger.info("=" * 30 + f"Epoch {current_epoch}" + "=" * 30)

            self.train_epoch(
                epoch=current_epoch,
                reporting_steps=reporting_steps
            )

            ypred, ytrue = self.test_epoch(current_epoch)

            # Evaluate model
            result_test = classification_report(
                ytrue,
                ypred,
                labels=list(range(len(self.labels))),
                target_names=self.labels,
                zero_division=0
            )

            logger.info(result_test)

            # Save training history
            if save_training_history:
                metrics = classification_report(
                    ytrue,
                    ypred,
                    labels=list(range(len(self.labels))),
                    target_names=self.labels,
                    zero_division=0,
                    output_dict=True
                )

                training_history.append({
                    "epoch": current_epoch,
                    "metrics": metrics
                })

                ModelService.save_training_history(
                    history=training_history,
                    file_path=history_path
                )

                logger.info(
                    f"Training history saved: {history_path}"
                )

            # Save checkpoint
            if save_checkpoint and current_epoch % checkpoint_interval == 0:
                checkpoint_path = os.path.join(
                    checkpoint_dir,
                    f"checkpoint_epoch_{current_epoch}.pth"
                )

                ModelService.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=current_epoch,
                    file_path=checkpoint_path,
                    labels=self.labels
                )

                logger.info(f"Checkpoint saved: {checkpoint_path}")

        logger.info("=" * 50 + "Completed!" + "=" * 50)