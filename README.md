# CNN Classification of Chest X-Ray Images

## Table of Contents

- [1. Overview](#1-overview)
- [2. Data](#2-data)
- [3. Model Architecture](#3-model-architecture)
- [4. Training Methodology](#4-training-methodology)
- [5. Results](#5-results)
- [6. How to Run the Program](#6-how-to-run-the-program)
- [Project Index](#project-index)

## Project Index

| File                                                                   | Purpose                                                                                            |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| [`main.py`](main.py)                                                   | Application entry point: prepares data, trains and saves the model, then runs example predictions. |
| [`configs/config.py`](configs/config.py)                               | Dataset, training, and model output settings.                                                      |
| [`models/cnn_model.py`](models/cnn_model.py)                           | CNN architecture definition.                                                                       |
| [`services/prepare_data_service.py`](services/prepare_data_service.py) | Dataset transforms and data loaders.                                                               |
| [`services/train_service.py`](services/train_service.py)               | Training loop, test evaluation, and report/history/checkpoint saving.                              |
| [`services/predict_service.py`](services/predict_service.py)           | Single-image and folder prediction.                                                                |
| [`services/model_service.py`](services/model_service.py)               | Model weights, checkpoints, and training history persistence.                                      |
| [`requirements.txt`](requirements.txt)                                 | Python package dependencies.                                                                       |

## 1. Overview

This project trains a PyTorch convolutional neural network (CNN) to classify chest X-ray images into three categories: **COVID-19**, **Normal**, and **Pneumonia**. It includes data loading and preprocessing, model training and evaluation, saving model artifacts, and example predictions for an image or folder.

The dataset is the [Chest X-Ray COVID19 Pneumonia dataset](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia/data). This project is intended for educational and research use. Its predictions are not a medical diagnosis and should not guide clinical decisions.

## 2. Data

The dataset contains 6,432 images in `ImageFolder` layout:

| Class       | Training images | Test images |
| ----------- | --------------: | ----------: |
| `COVID19`   |             460 |         116 |
| `NORMAL`    |           1,266 |         317 |
| `PNEUMONIA` |           3,418 |         855 |
| **Total**   |       **5,144** |   **1,288** |

Download and extract the dataset so the project has this directory structure:

```text
data/
├── train/
│   ├── COVID19/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── COVID19/
    ├── NORMAL/
    └── PNEUMONIA/
```

The dataset is not included in the repository. `ImageFolder` derives class labels from the folder names, in alphabetical order: `COVID19`, `NORMAL`, `PNEUMONIA`.

Images are resized to **224 × 224** and converted to tensors. Training images also receive a random horizontal flip and a random rotation of up to 15 degrees. Test images are resized without random augmentation. The class counts are imbalanced, with Pneumonia making up most of the images, so accuracy should be considered alongside per-class and macro-averaged metrics.

## 3. Model Architecture

The project uses a custom, VGG-inspired CNN, as illustrated below.

<img width="1408" height="768" alt="Gemini_Generated_Image_vv5of6vv5of6vv5o" src="https://github.com/user-attachments/assets/28d081f0-bcb0-4624-84f7-9734adb74869" />

The feature extractor has 17 convolution layers. Each convolution uses a 3 × 3 kernel, stride 1, and padding 1, followed by batch normalization and ReLU6. Seven 2 × 2 max-pooling layers reduce the spatial dimensions. The channel progression is:

```text
3 → 16 → 16 → 32 → 32 → 64 → 64 → 128 → 128
  → 256 → 256 → 256 → 512 → 512 → 512 → 512 → 512 → 512
```

For a 224 × 224 input, the feature extractor outputs 512 × 1 × 1. The flattened features pass through a linear layer that produces three class logits.

## 4. Training Methodology

Training is managed by `TrainService`. It learns from the training split in mini-batches, then measures performance on the test split at the end of every epoch. Test images are used for reporting only; their predictions do not contribute gradients or weight updates.

### Configuration

The defaults in [`configs/config.py`](configs/config.py) define the data pipeline, optimizer, training duration, and output locations:

| Setting             | Default                               |
| ------------------- | ------------------------------------- |
| Device              | CUDA when available; otherwise CPU    |
| Dataset directory   | `data/`                               |
| Input size          | `224 × 224`                           |
| Training rotation   | Up to 15 degrees                      |
| Batch size          | 128                                   |
| Data loader workers | 4                                     |
| Epochs              | 10                                    |
| Loss                | Cross-entropy                         |
| Optimizer           | SGD                                   |
| Learning rate       | 0.01                                  |
| Momentum            | 0.9                                   |
| Weight decay        | 0.0005                                |
| Model weights       | `output/weights/cnn_model.pth`        |
| Checkpoints         | `output/checkpoints/`, every 5 epochs |
| Training history    | `output/training_history.json`        |

CUDA is selected when PyTorch detects a compatible GPU; otherwise, training runs on the CPU. Checkpoint saving and training-history saving are enabled by default.

### Input Batches

`PrepareDataService` loads images from the class folders with PyTorch's `ImageFolder`. Each image is resized to 224 × 224 and converted to a tensor. During training, a random horizontal flip and a random rotation of up to 15 degrees are also applied. These transformations vary the training examples between passes; test images receive no random augmentation.

The data loader groups up to 128 images into a mini-batch. Training batches are shuffled so the model sees examples in a different order each epoch. Test batches are not shuffled. With 5,144 training images, an epoch consists of about 41 mini-batches (the final batch may be smaller).

### Weight Updates

For every training batch, the model produces three raw scores (logits) per image, one for each class. `CrossEntropyLoss` compares those scores with the correct class IDs and returns a loss: a lower loss means the model assigned better scores to the correct classes. The optimizer then adjusts the model weights to reduce that loss:

```text
images and labels → model logits → cross-entropy loss
                                   ↓
                         compute gradients
                                   ↓
                          update CNN weights
```

The optimizer is stochastic gradient descent (SGD) with learning rate `0.01`, momentum `0.9`, and weight decay `0.0005`. The learning rate controls update size. Momentum carries part of the previous update forward to smooth optimization, while weight decay discourages unnecessarily large weights. The training code clears old gradients, calculates new gradients by backpropagation, and applies an optimizer step for each batch. The training loss is logged every 60 batches.

The default run processes the complete training set for 10 epochs. No class weighting or balanced sampler is configured, so the model sees the natural class distribution in the training data.

### Test Evaluation and Metrics

After each epoch, the model switches to evaluation mode and predicts labels for the test set without calculating gradients. The predicted class is the index of the largest logit. A scikit-learn classification report is logged after each evaluation.

The report includes precision (how many predictions for a class were correct), recall (how many examples of that class were found), and F1-score (a combined measure of precision and recall). Support is the number of test examples in each class. The macro average gives each class equal weight; the weighted average accounts for each class's number of examples. This distinction matters because the dataset contains many more Pneumonia images than COVID19 images. The test metrics are recorded at every epoch, but the code does not use a separate validation split.

### Saved Training Artifacts

Training history is written to `output/training_history.json` after every epoch and contains the epoch number and classification metrics. A checkpoint is saved every five epochs (epochs 5 and 10 by default) under `output/checkpoints/`; it includes the model weights, optimizer state, epoch number, and class labels for later inspection or use when continuing training. At the end of training, the final model weights are saved to `output/weights/cnn_model.pth`. `main.py` then reloads those weights and runs its single-image and folder prediction examples.

## 5. Results

The reported test-set classification results after 10 epochs are:

```text
              precision    recall  f1-score   support

     COVID19       0.98      0.97      0.97       116
      NORMAL       0.96      0.89      0.92       317
   PNEUMONIA       0.96      0.99      0.97       855

    accuracy                           0.96      1288
   macro avg       0.97      0.95      0.96      1288
weighted avg       0.96      0.96      0.96      1288
```

| Metric            | Result |
| ----------------- | -----: |
| Test images       |  1,288 |
| Accuracy          |    96% |
| Macro precision   |    97% |
| Macro recall      |    95% |
| Macro F1-score    |    96% |
| Weighted F1-score |    96% |

Pneumonia has the highest recall at 99%; Normal has the lowest recall at 89%. These results describe the reported experiment on this dataset and do not establish performance on other data or clinical validity.

## 6. How to Run the Program

### 1. Get the project and dataset

```bash
git clone https://github.com/programmerHoangBao/Convolutional-Neural-Network.git
cd Convolutional-Neural-Network
```

Download the dataset linked in the [Overview](#overview) and arrange it under `data/train/` and `data/test/` as shown in [Data](#data).

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Python 3.12 or later is recommended. Install the packages listed in `requirements.txt` and PyTorch with Torchvision:

```bash
python -m pip install -r requirements.txt
python -m pip install torch torchvision
```

For NVIDIA GPU training, install a PyTorch build compatible with your GPU driver and CUDA setup. The application automatically uses CUDA when PyTorch reports it as available; otherwise it uses the CPU.

### 4. Create output folders and run

Start training, evaluation, model saving, and the prediction examples with:

```bash
python main.py
```

`main.py` also predicts one sample image at `data/test/COVID19/COVID19(460).jpg` and then predicts images under `data/test/`. If that sample filename is not present in your dataset, change the `image_path` value in `main.py` to the path of an existing image before running.

The saved model is written to `output/weights/cnn_model.pth`; checkpoints and training metrics are written under `output/checkpoints/` and `output/training_history.json`.
