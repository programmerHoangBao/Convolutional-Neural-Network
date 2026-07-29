# IMAGE DATA VISUALIZATION

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. The Role of Image Data Visualization](#2-the-role-of-image-data-visualization)
- [3. The Process of Image Data Visualization](#3-the-process-of-image-data-visualization)
  - [3.1 Image Reading](#31-image-reading)
  - [3.2 Image Display](#32-image-display)
  - [3.3 Size Checking](#33-size-checking)
  - [3.4 Label Verification](#34-label-verification)
  - [3.5 Histogram Analysis](#35-histogram-analysis)
  - [3.6 RGB Analysis](#36-rgb-analysis)
  - [3.7 Annotation Checking](#37-annotation-checking)
  - [3.8 Data Augmentation](#38-data-augmentation)
  - [3.9 Feature Visualization](#39-feature-visualization)
  - [3.10 Model Explainability](#310-model-explainability)
- [4. Summary of the Image Data Visualization Pipeline](#summary-of-the-image-data-visualization-pipeline)

## 1 Introduction

- In **Computer Vision task**, the primary data consists mainly image or videos. The quality of the image dataset directly affects the performance of machine learning and deep learning models. Before proceeding with preprocessing or model training, data visualization is an important step that helps researchers better understand the characteristics of the dataset, detect anomalies, and evaluate data quality
- Image Data Visualization is the process of representing image data in various visual forms such as sample images, charts, histograms, heatmaps, size distributions, label distributions, and feature spaces. These methods help evaluate the dataset from multiple perspectives, thereby enabling the selection of appropriate preprocessing and training approaches.
- In modern Deep Learning projects, visualization is not only used before training but is also applied throughout the model development process to explain prediction results and analyze the learning capability of neural networks.

## 2 The Role Of Image Data Visualization

- Data visualization brings many benefits to the research and development process of image recognition systems.
- The main objective include:
  - Understand the structure of the dataset.
  - Check image quality.
  - Detect corrupted data.
  - Evaluate class balance.
  - Label verification
  - Analyze color distribution
  - Support the selection of preprocessing methods.
  - Assess the effectiveness of data augmentation
  - Explain the decisions of Deep learning models
- The general process of building a data model:

```text
Dataset → Visualization → Data Analysis → Preprocessing → Training
                          → Model Evaluation → Visualization Again
```

## 3 The Process Of Image Data Visualization

- The visualization process is usually carried out through the following steps:

```text
Data collection → Image reading → Image Display → Size Checking → Label Verification
                  → Histogram Analysis → RGB Analysis → Annotation Checking → Data Augmentation
                    → Feature Visualization → Model Explainability
```

### 3.1 Image reading

- We introduce image reading with OpenCV. This offers the following advantages:
  - Very fast
  - Supports multiple image formats
  - Integrates various image processing algorithms
- Note that OpenCV reads images in BGR format by default, so we need to convert them back to RGB in order to display the image correctly (since images are usually in RGB).

```python
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

- How to Read Image Data:

* Image reading from image path:

```python
import cv2
image = cv2.imread("image.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

- Image reading from folder:

```python
from glob import glob
import cv2

image_paths = glob("dataset/*")
images = []

for path in image_paths:
    image = cv2.imread(path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    images.append(image_rgb)
```

# 3.2 Image Display

## Purpose

Image display is the first visual inspection step after loading images into memory. It allows researchers to confirm that images have been read correctly before any further processing.

---

## Functions

- Verify that images are loaded successfully.
- Detect corrupted or unreadable images.
- Check image orientation.
- Observe brightness and contrast.
- Identify image artifacts.
- Confirm that RGB/BGR conversion is correct.

---

## Importance

This is one of the simplest but most important quality control steps.

Without displaying images, researchers may unknowingly train models on:

- Broken images
- Wrong color channels
- Rotated images
- Completely black images
- Incorrect preprocessing

---

## When should it be applied?

- Immediately after reading images.
- Before preprocessing.
- After data augmentation.
- Before model training.

---

## Example

```python
import matplotlib.pyplot as plt

plt.imshow(image_rgb)
plt.title("Sample Image")
plt.axis("off")
plt.show()
```

Display multiple images.

```python
fig, axes = plt.subplots(2,3, figsize=(8,6))

for ax, img in zip(axes.ravel(), images[:6]):
    ax.imshow(img)
    ax.axis("off")

plt.show()
```

---

# 3.3 Size Checking

## Purpose

Image size checking analyzes the dimensions and resolution of every image.

---

## Functions

- Find inconsistent image sizes.
- Compute average width and height.
- Detect extremely small images.
- Detect extremely large images.
- Estimate GPU memory requirements.

---

## Importance

CNNs require fixed input sizes.

Examples:

- ResNet → 224×224
- EfficientNet → 224×224
- YOLO → 640×640

If image sizes vary significantly, preprocessing becomes necessary.

---

## When should it be applied?

Before resizing images.

---

## Example

```python
import cv2

image = cv2.imread("image.jpg")

height, width = image.shape[:2]

print(height)
print(width)
```

For an entire dataset:

```python
sizes = []

for path in image_paths:
    img = cv2.imread(path)
    h, w = img.shape[:2]
    sizes.append((w, h))
```

Visualize the distribution.

```python
import matplotlib.pyplot as plt

widths = [w for w, h in sizes]

plt.hist(widths, bins=20)

plt.xlabel("Width")
plt.ylabel("Frequency")
plt.show()
```

---

# 3.4 Label Verification

## Purpose

Verify that image labels are correct and complete.

---

## Functions

- Check missing labels.
- Check duplicated labels.
- Detect incorrect annotations.
- Analyze class balance.

---

## Importance

Incorrect labels directly reduce model performance.

Even a small percentage of mislabeled images can noticeably decrease classification accuracy.

---

## When should it be applied?

Before training.

Especially important for:

- Classification
- Detection
- Segmentation

---

## Example

Suppose labels are stored in a CSV file.

```python
import pandas as pd

labels = pd.read_csv("labels.csv")

print(labels.head())
```

Count each class.

```python
labels["class"].value_counts()
```

Visualize label distribution.

```python
labels["class"].value_counts().plot(kind="bar")
```

---

# 3.5 Histogram Analysis

## Purpose

Analyze pixel intensity distributions.

---

## Functions

Histograms help detect:

- Underexposed images
- Overexposed images
- Low contrast
- High contrast

---

## Importance

Useful when selecting preprocessing techniques.

For example:

- Histogram Equalization
- CLAHE
- Contrast enhancement

---

## When should it be applied?

Before preprocessing.

---

## Example

```python
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

hist = cv2.calcHist(
    [gray],
    [0],
    None,
    [256],
    [0,256]
)

plt.plot(hist)
plt.show()
```

---

# 3.6 RGB Analysis

## Purpose

Analyze color information.

---

## Functions

- Examine Red distribution.
- Examine Green distribution.
- Examine Blue distribution.
- Detect color imbalance.

---

## Importance

Some datasets are highly color-dependent.

Examples:

- Plant disease
- Medical imaging
- Satellite imagery
- Food recognition

---

## When should it be applied?

Before normalization.

---

## Example

```python
colors = ("r","g","b")

for i, c in enumerate(colors):
    hist = cv2.calcHist(
        [image_rgb],
        [i],
        None,
        [256],
        [0,256]
    )
    plt.plot(hist, color=c)

plt.show()
```

---

# 3.7 Annotation Checking

## Purpose

Verify annotation quality.

---

## Functions

Object Detection:

- Bounding boxes
- Coordinates
- Missing boxes

Segmentation:

- Masks
- Polygon boundaries

Keypoints:

- Landmark locations

---

## Importance

Poor annotations lead to poor model performance.

---

## When should it be applied?

Before training detection or segmentation models.

---

## Example

Draw a bounding box.

```python
import cv2

x, y, w, h = 50, 80, 120, 150

cv2.rectangle(
    image_rgb,
    (x, y),
    (x+w, y+h),
    (255,0,0),
    2
)

plt.imshow(image_rgb)
plt.show()
```

---

# 3.8 Data Augmentation

## Purpose

Generate new training samples.

---

## Functions

Increase dataset diversity.

Common transformations:

- Flip
- Rotate
- Crop
- Scale
- Brightness
- Noise

---

## Importance

Helps reduce overfitting.

Improves generalization.

---

## When should it be applied?

Training phase only.

Never augment validation or test datasets.

---

## Example

Using **Albumentations**.

```python
from albumentations import Compose

transform = Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
])

augmented = transform(image=image_rgb)

image_aug = augmented["image"]
```

---

# 3.9 Feature Visualization

## Purpose

Visualize features learned by CNNs.

---

## Functions

- Observe convolution filters.
- Visualize feature maps.
- Understand extracted patterns.

---

## Importance

Shows what the network is learning.

Useful for debugging.

---

## When should it be applied?

After training.

---

## Example

PyTorch feature map.

```python
feature = model.features(image_tensor)

plt.imshow(
    feature[0][0].detach().cpu(),
    cmap="gray"
)
```

This displays the activation map of the first feature channel from a convolutional layer, helping visualize which image regions strongly activate that filter.

---

# 3.10 Model Explainability

## Purpose

Explain why a deep learning model makes a particular prediction.

---

## Functions

Common explainability methods include:

- Grad-CAM
- Grad-CAM++
- Score-CAM
- SHAP
- LIME
- Attention Maps

---

## Importance

Model explainability is essential in high-stakes applications where understanding the reasoning behind predictions is as important as accuracy.

Examples include:

- Medical diagnosis
- Autonomous driving
- Industrial inspection
- Security systems

It increases trust in the model, helps detect bias or failure cases, and supports debugging and model improvement.

---

## When should it be applied?

- After model training.
- During model evaluation.
- Before deploying models in critical applications.
- When interpreting incorrect predictions.

---

## Example (Grad-CAM)

```python
from pytorch_grad_cam import GradCAM

target_layers = [model.layer4[-1]]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=image_tensor
)

plt.imshow(image_rgb)
plt.imshow(grayscale_cam[0], cmap="jet", alpha=0.5)
plt.axis("off")
plt.show()
```

The resulting heatmap highlights the image regions that contributed most to the model's prediction, making it easier to interpret the network's decision-making process.

---

# Summary of the Image Data Visualization Pipeline

| Step                      | Primary Purpose                                                  | Importance                                                                                         | Typical Stage                        |
| ------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------------------ |
| **Image Reading**         | Load image data from files or directories into memory            | Ensure images are successfully loaded and converted into a usable format for subsequent processing | Immediately after data collection    |
| **Image Display**         | Verify image loading and appearance                              | Ensure images are correctly read and displayed                                                     | Immediately after image reading      |
| **Size Checking**         | Analyze image dimensions and resolution                          | Standardize input size for deep learning models                                                    | Before preprocessing                 |
| **Label Verification**    | Validate labels and inspect class distribution                   | Prevent training on incorrect or imbalanced labels                                                 | Before training                      |
| **Histogram Analysis**    | Examine pixel intensity distribution                             | Guide contrast enhancement and brightness correction                                               | Before preprocessing                 |
| **RGB Analysis**          | Analyze color channel distributions                              | Understand color characteristics and normalization needs                                           | Before preprocessing                 |
| **Annotation Checking**   | Verify bounding boxes, masks, or keypoints                       | Ensure annotation quality for detection and segmentation tasks                                     | Before training                      |
| **Data Augmentation**     | Generate diverse training samples                                | Improve generalization and reduce overfitting                                                      | During training only                 |
| **Feature Visualization** | Visualize learned feature maps and filters                       | Understand feature extraction and debug CNNs                                                       | During or after training             |
| **Model Explainability**  | Interpret model predictions with heatmaps or attribution methods | Increase transparency, trust, and error analysis                                                   | After training and during evaluation |
