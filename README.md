# Dogs vs Cats Image Classifier

Binary image classification using a VGG16-inspired CNN architecture with PyTorch.

## Project Overview

This project classifies images of dogs and cats using a Convolutional Neural Network based on the VGG16 architecture. The dataset contains 25,000 labeled images from the Kaggle Dogs vs Cats competition.

1. **Load and explore** the image dataset (25,000 images)
2. **Visualize** sample images, size distributions, and transformed batches
3. **Build a VGG16-inspired CNN** with Conv2D blocks and Dense layers
4. **Optimize** with early stopping, learning rate scheduling, and checkpointing
5. **Save** the best model for deployment

> **Note:** TensorFlow/Keras is not compatible with Python 3.14. This implementation uses PyTorch with an identical VGG16 architecture.

## Dataset

- **Source:** [Dogs vs Cats](https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip) (Kaggle competition)
- **25,000 images** — 12,500 dogs + 12,500 cats
- **Format:** `.jpg` files labeled by filename (`dog.0.jpg`, `cat.0.jpg`)
- Automatically split 80/20 into train/test sets with class subdirectories

## Architecture

VGG16-inspired CNN:
- 5 convolutional blocks (64 → 128 → 256 → 512 → 512 filters)
- MaxPool2d after each block
- 2 fully connected layers (4096 units) with dropout
- Binary classification output (2 classes)

## Project Structure

```
image_classifier/
├── data/
│   ├── raw/                  # Downloaded dataset
│   │   └── dogs-vs-cats/
│   │       └── train/        # 25,000 original images
│   ├── interim/
│   └── processed/
│       ├── train/            # Organized by class
│       │   ├── dogs/
│       │   └── cats/
│       └── test/
│           ├── dogs/
│           └── cats/
├── models/                   # Saved model weights (.pth)
├── src/
│   ├── explore.ipynb         # Full notebook (all 5 steps)
│   ├── app.py                # Main training script
│   └── utils.py              # Dataset download utilities
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

The dataset (~555 MB) is downloaded automatically by the notebook, or manually:
```bash
python -c "from src.utils import downloadDataset; downloadDataset()"
```

## Usage

**Notebook (recommended):** Open `src/explore.ipynb` and run all cells.

**Script:** Run `python src/app.py` from the project root.

## Key Features

- **Data augmentation:** Random flips, rotation, color jitter
- **Early stopping:** Prevents overfitting by monitoring validation loss
- **LR scheduling:** Reduces learning rate on plateau
- **Model checkpointing:** Saves only the best-performing model
- **Visualization:** Training curves, sample predictions with correctness highlighting
