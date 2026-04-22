# Hair Disease Prediction — Model Training

This repository contains the model training notebook for a deep learning-based hair and scalp disease classifier. The full application is currently under development; this notebook documents the training pipeline only.

---

## What This Notebook Does

Trains an image classification model to identify **10 hair and scalp conditions** from photographs using transfer learning with **ResNet50**.

---

## Diseases Classified

1. Alopecia Areata
2. Contact Dermatitis
3. Folliculitis
4. Head Lice
5. Lichen Planus
6. Male Pattern Baldness
7. Psoriasis
8. Seborrheic Dermatitis
9. Telogen Effluvium
10. Tinea Capitis

---

## Dataset

**Source:** [Kaggle — Hair Diseases by sundarannamalai](https://www.kaggle.com/datasets/sundarannamalai/hair-diseases)

The dataset is split into `train`, `val`, and `test` directories, each organized by class name. Images are resized to **224×224** pixels.

---

## Model Architecture

ResNet50 (pre-trained on ImageNet, fully fine-tuned) with a custom classification head:

```
ResNet50 (all layers trainable)
    ↓
GlobalAveragePooling2D
    ↓
Dense(64, ReLU)
    ↓
Dropout(0.5)
    ↓
Dense(10, Softmax)
```

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Loss | Categorical Crossentropy |
| Batch Size | 32 |
| Epochs | 15 |

Model checkpoints are saved after every epoch as `.h5` files.

---

## Requirements

```bash
pip install tensorflow opencv-python numpy kaggle
```

---
