# CNN Image Classification for COVID-19, Normal, and Pneumonia

## Table of Contents

- [1. Overview](#1-overview)
- [2. Data](#2-data)
  - [2.1 Dataset Classes](#21-dataset-classes)
  - [2.2 Directory Structure](#22-directory-structure)
  - [2.3 Image Characteristics](#23-image-characteristics)
  - [2.4 Image Resizing](#24-image-resizing)
- [3. CNN Model Architecture](#3-cnn-model-architecture)
- [4. Training Method](#4-training-method)
  - [4.1 DataLoader](#41-dataloader)
  - [4.2 Loss Function](#42-loss-function)
  - [4.3 Optimizer: SGD](#43-optimizer-sgd)
  - [4.4 Training Configuration](#44-training-configuration)
- [5. Achieved Results](#5-achieved-results)
  - [5.1 Overall Performance](#51-overall-performance)
  - [5.2 Performance by Class](#52-performance-by-class)
  - [5.3 Interpretation](#53-interpretation)
- [6. Project Pipeline](#6-project-pipeline)
- [7. Technologies](#7-technologies)
- [8. Conclusion](#8-conclusion)
- [9. Installation Guide](#9-installation-guide)

## 1. Overview

This project implements a **Convolutional Neural Network (CNN)** using **PyTorch** to classify chest X-ray images into three categories:

* **COVID-19**
* **Normal**
* **Pneumonia**

The dataset is obtained from Kaggle:

**Dataset:** [Chest X-Ray COVID19 Pneumonia](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia/data)

The main objective is to build a deep learning model that can automatically learn visual patterns from chest X-ray images and classify them into the corresponding disease category.

This type of image classification problem can help demonstrate how CNNs can be applied to **medical image analysis**, particularly as a research and educational approach for distinguishing different conditions from chest X-ray images.

> **Disclaimer:** This project is for educational and research purposes only. The model should not be used as a medical diagnostic system or as a replacement for professional clinical evaluation.

---

# 2. Data

## 2.1 Dataset Classes

The dataset contains three classes:

```text
COVID19
NORMAL
PNEUMONIA
```

The dataset is divided into separate training and testing sets.

### Training Set

| Class     | Number of Images |
| --------- | ---------------: |
| COVID-19  |              460 |
| Normal    |            1,266 |
| Pneumonia |            3,418 |
| **Total** |        **5,144** |

### Test Set

| Class     | Number of Images |
| --------- | ---------------: |
| COVID-19  |              116 |
| Normal    |              317 |
| Pneumonia |              855 |
| **Total** |        **1,288** |

Therefore, the complete dataset used in this project contains:

```text
Training images: 5,144
Testing images:  1,288
Total images:    6,432
```

The dataset is **imbalanced**, with Pneumonia being the majority class.

In the training set:

```text
COVID19    → 460 images
NORMAL     → 1,266 images
PNEUMONIA  → 3,418 images
```

This imbalance should be considered when interpreting the model's performance. Therefore, metrics such as **precision, recall, and F1-score** are evaluated in addition to accuracy.

---

## 2.2 Directory Structure

The dataset is organized according to the `ImageFolder` format used by PyTorch:

```text
Data/
├── train/
│   ├── COVID19/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   │
│   ├── NORMAL/
│   │   ├── image_001.jpg
│   │   ├── image_002.jpg
│   │   └── ...
│   │
│   └── PNEUMONIA/
│       ├── image_001.jpg
│       ├── image_002.jpg
│       └── ...
│
└── test/
    ├── COVID19/
    │   ├── image_001.jpg
    │   └── ...
    │
    ├── NORMAL/
    │   ├── image_001.jpg
    │   └── ...
    │
    └── PNEUMONIA/
        ├── image_001.jpg
        └── ...
```

Each subdirectory represents one class. `torchvision.datasets.ImageFolder` automatically assigns a numerical label based on the class directory names.

For example:

```text
COVID19    → 0
NORMAL     → 1
PNEUMONIA  → 2
```

---

## 2.3 Image Characteristics

The images in the dataset do **not** have a consistent size.

### Training Set

| Class     | Minimum Size (H, W) | Maximum Size (H, W) |
| --------- | ------------------- | ------------------- |
| COVID-19  | 224 × 224           | 5623 × 4757         |
| Normal    | 984 × 496           | 2889 × 2713         |
| Pneumonia | 382 × 127           | 2771 × 2272         |

### Test Set

| Class     | Minimum Size (H, W) | Maximum Size (H, W) |
| --------- | ------------------- | ------------------- |
| COVID-19  | 286 × 237           | 4248 × 4095         |
| Normal    | 874 × 672           | 2914 × 2624         |
| Pneumonia | 508 × 218           | 2160 × 2304         |

The image dimensions vary significantly between samples.

For example, the training set contains images ranging from:

```text
224 × 224
```

to:

```text
5623 × 4757
```

Therefore, the images cannot be directly combined into fixed-size batches.

---

## 2.4 Image Resizing

**Yes, the images need to be resized before being passed to this CNN.**

The model expects a consistent input size, while the original dataset contains images with different dimensions.

The preprocessing pipeline therefore uses:

```python
transforms.Resize((224, 224))
```

After resizing, every image has:

```text
Height = 224
Width  = 224
```

For RGB images:

```text
224 × 224 × 3
```

After `ToTensor()`:

```text
3 × 224 × 224
```

This gives the CNN a consistent input shape for every sample.

### Training preprocessing

```python
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
```

The training set uses two augmentation techniques:

* `RandomHorizontalFlip()` randomly flips images horizontally.
* `RandomRotation(15)` randomly rotates images by up to ±15°.

These transformations create variations of training images and can help reduce overfitting.

### Testing preprocessing

```python
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
```

The test set does not use random augmentation. Images are only resized and converted to tensors so that evaluation is performed on a consistent representation of the test data.

---

# 3. CNN Model Architecture

The project uses a custom CNN architecture inspired by the **VGG family**.

The main idea is to use multiple `3×3` convolution layers followed by max-pooling layers.


The architecture can be summarized as:

<img width="1408" height="768" alt="Gemini_Generated_Image_vv5of6vv5of6vv5o" src="https://github.com/user-attachments/assets/28d081f0-bcb0-4624-84f7-9734adb74869" />

Each convolutional block contains:

```text
Conv2d
   ↓
BatchNorm2d
   ↓
ReLU6
```

followed by Max Pooling at the specified positions.

### Convolution

The convolution layers use:

```text
Kernel size = 3 × 3
Stride      = 1
Padding     = 1
```

Using `padding=1` with a `3×3` kernel and stride `1` preserves the spatial dimensions of the feature map.

### Batch Normalization

`BatchNorm2d` normalizes intermediate activations and helps stabilize and accelerate the training process.

### ReLU6

The model uses `ReLU6` as the activation function:

```text
ReLU6(x) = min(max(0, x), 6)
```

### Max Pooling

The model uses:

```python
nn.MaxPool2d(kernel_size=2, stride=2)
```

to reduce the spatial dimensions of the feature maps.

This gradually changes the representation from:

```text
224 × 224
```

to:

```text
112 × 112
56 × 56
28 × 28
14 × 14
7 × 7
3 × 3
1 × 1
```

while increasing the number of feature channels.

### Classification Head

After feature extraction, the output is:

```text
512 × 1 × 1
```

which is flattened into:

```text
512
```

features.

The final fully connected layer is:

```python
nn.Linear(
    in_features=512,
    out_features=3
)
```

It produces three logits corresponding to:

```text
COVID19
NORMAL
PNEUMONIA
```

---

# 4. Training Method

## 4.1 DataLoader

The datasets are loaded using PyTorch `DataLoader` objects.

```python
batch_size = 128
```

Therefore, the model processes up to **128 images per mini-batch**.

For the training set:

```python
shuffle=True
```

is used to randomly reorder the samples between epochs.

For the test set:

```python
shuffle=False
```

is used because the order of test samples does not need to be randomized.

---

## 4.2 Loss Function

The model uses **Cross Entropy Loss**:

```python
loss_func = nn.CrossEntropyLoss()
```

Cross Entropy Loss is commonly used for multi-class classification.

The CNN produces three logits:

```text
[COVID19 score, NORMAL score, PNEUMONIA score]
```

and the loss compares these predictions with the correct class label.

The training objective is to minimize this loss.

---

## 4.3 Optimizer: SGD

The model is trained using **Stochastic Gradient Descent (SGD)**:

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=5e-4
)
```

The main parameters are:

| Parameter     |  Value | Purpose                             |
| ------------- | -----: | ----------------------------------- |
| Learning rate | `0.01` | Controls the size of weight updates |
| Momentum      |  `0.9` | Helps accelerate optimization       |
| Weight decay  | `5e-4` | Provides regularization             |

The basic training process for each mini-batch is:

```text
Input images
     ↓
Forward propagation
     ↓
Calculate predictions
     ↓
Calculate Cross Entropy Loss
     ↓
Backpropagation
     ↓
Calculate gradients
     ↓
SGD optimizer
     ↓
Update weights
```

The corresponding code is:

```python
outputs = model(images)
loss = loss_func(outputs, labels)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## 4.4 Training Configuration

The model is trained for:

```python
n_epoch = 10
```

Therefore, the entire training dataset is processed **10 times**.

The training loop is:

```text
Epoch
  │
  ├── Train model on training set
  │
  ├── Evaluate on test set
  │
  └── Generate classification report
```

---

# 5. Achieved Results

After training for 10 epochs, the CNN achieved the following results on the test set:

```text
              precision    recall  f1-score   support

     COVID19       0.98      0.97      0.97       116
      NORMAL       0.96      0.89      0.92       317
   PNEUMONIA       0.96      0.99      0.97       855

    accuracy                           0.96      1288
   macro avg       0.97      0.95      0.96      1288
weighted avg       0.96      0.96      0.96      1288
```

## 5.1 Overall Performance

The model achieved:

| Metric             |  Result |
| ------------------ | ------: |
| Test samples       |   1,288 |
| Accuracy           | **96%** |
| Macro Precision    | **97%** |
| Macro Recall       | **95%** |
| Macro F1-score     | **96%** |
| Weighted Precision | **96%** |
| Weighted Recall    | **96%** |
| Weighted F1-score  | **96%** |

The model correctly classified approximately:

```text
1,288 × 0.96 ≈ 1,236 images
```

---

## 5.2 Performance by Class

| Class     | Precision | Recall | F1-score |
| --------- | --------: | -----: | -------: |
| COVID19   |      0.98 |   0.97 |     0.97 |
| NORMAL    |      0.96 |   0.89 |     0.92 |
| PNEUMONIA |      0.96 |   0.99 |     0.97 |

### COVID-19

The model achieved an F1-score of **97%**, with:

* Precision: **98%**
* Recall: **97%**

This indicates strong performance in identifying COVID-19 images.

### Normal

The model achieved:

* Precision: **96%**
* Recall: **89%**
* F1-score: **92%**

The lower recall indicates that the `NORMAL` class is the most challenging class for the model. Some normal images are incorrectly classified as COVID-19 or Pneumonia.

### Pneumonia

The model achieved:

* Precision: **96%**
* Recall: **99%**
* F1-score: **97%**

The **99% recall** indicates that the model successfully identifies most of the Pneumonia images in the test set.

---

## 5.3 Interpretation

Overall, the model demonstrates strong classification performance on this dataset, achieving a **96% accuracy** and **96% macro F1-score**.

The best recall was obtained for:

```text
PNEUMONIA → 99%
```

while the lowest recall was:

```text
NORMAL → 89%
```

Because the dataset is imbalanced, especially with Pneumonia representing the majority class, accuracy should not be considered alone. The macro-averaged precision, recall, and F1-score provide additional information about performance across all three classes.

> These results are specific to this dataset and experimental configuration. They do not establish clinical validity or generalization to other hospitals, populations, imaging devices, or datasets.

---

# 6. Project Pipeline

The complete pipeline can be summarized as:

```text
Kaggle Dataset
      │
      ▼
Load Images
      │
      ▼
Resize to 224 × 224
      │
      ├── Training → Data Augmentation
      │
      └── Testing  → No Random Augmentation
      │
      ▼
PyTorch DataLoader
      │
      ▼
CNN Model
      │
      ├── Conv2D
      ├── BatchNorm
      ├── ReLU6
      └── MaxPool
      │
      ▼
Flatten
      │
      ▼
Fully Connected Layer
      │
      ▼
3 Class Logits
      │
      ▼
Cross Entropy Loss
      │
      ▼
Backpropagation
      │
      ▼
SGD
      │
      ▼
Updated Model
      │
      ▼
Test Dataset
      │
      ▼
Classification Report
```

---

# 7. Technologies

* **Python**
* **PyTorch**
* **Torchvision**
* **Scikit-learn**
* **NumPy**
* **Matplotlib**
* **Kaggle Dataset**
* **CUDA GPU** for model training

---

# 8. Conclusion

This project demonstrates an end-to-end **CNN image classification pipeline** for chest X-ray images.

The main steps include:

1. Loading the COVID-19, Normal, and Pneumonia chest X-ray dataset.
2. Resizing images to a fixed `224 × 224` resolution.
3. Applying data augmentation to the training data.
4. Building a VGG-inspired CNN architecture.
5. Training with Cross Entropy Loss and SGD.
6. Evaluating the model using precision, recall, F1-score, and accuracy.

The trained model achieved **96% accuracy** and **96% macro F1-score** on the test set, demonstrating strong performance on the provided dataset while also showing that the `NORMAL` class remains comparatively more difficult to classify.

# 9. Installation Guide

- You can run directly on Kaggle with the published project link: [CNN Chest X-Ray COVID-19 Pneumonia Notebook](https://www.kaggle.com/code/nhbuniversity/cnn-chest-xray-covid19-pneumonia)

- You can also run it on your personal computer, but your machine must have at least the minimum configuration shown in the table below:
  
| Ingredient | Specifications |
| --- | --- |
| **CPU** | Intel Xeon CPU @ 2.00 GHz |
| **EC/TC** | 2 cores / 4 threads |
| **RAM** | 30 GB |
| **GPU** | 2 × Tesla T4 |
| **VRAM** | 15 GB per GPU |
| **OS** | Linux x86_64 |

- Python version 3.11.5.
- Step 1: Clone project.
- Step 2: Open the terminal in the project directory and run the command ```pip install -r requirements.txt ```
- Step 3: Open the file cnn-chest-xray-covid19-pneumonia.ipynb and run it on compilers that support Jupyter notebooks such as VS Code, Anaconda, etc. 
