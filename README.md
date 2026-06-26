# Food Freshness Analysis — Fresh vs. Rotten Image Classification

Deep-learning image classification that labels fruits and vegetables as **fresh** or **rotten** using convolutional neural networks. The system provides automated produce quality assessment through computer vision.

This was a course project for CSC 381/481 (Introduction to Image Processing).

## Overview

Manual inspection of produce freshness is slow and subjective. This project trains and compares two CNN approaches to automate that judgment from a single image, with applications in grocery quality control, supply-chain monitoring, and food-waste reduction.

Two models are built and compared:

1. **Custom CNN** — built from scratch with multiple convolutional layers and dropout regularization, designed for binary classification.
2. **VGG-16 Transfer Learning** — pre-trained VGG-16 (ImageNet weights) fine-tuned for the fresh/rotten task.

## Dataset

**Fruit And Vegetable Diseases Dataset** — 28 fruit and vegetable types, each split into `Healthy` and `Rotten`, giving a binary fresh-vs-rotten label.

Categories include: Apple, Banana, Bellpepper, Carrot, Cucumber, Grape, Guava, Jujube, Mango, Orange, Pomegranate, Potato, Strawberry, and Tomato (each in Healthy and Rotten variants).

The dataset is **not included** in this repository because of its size (tens of thousands of images). It is publicly available on Kaggle:

- https://www.kaggle.com/datasets/muhammad0subhan/fruit-and-vegetable-disease-healthy-vs-rotten

After downloading, the expected layout is:

```
Fruit And Vegetable Diseases Dataset/
├── Apple__Healthy/
├── Apple__Rotten/
├── Banana__Healthy/
├── Banana__Rotten/
└── ... (28 class folders)
```

Update the dataset path at the top of the notebook to point to wherever you place it.

## Technical highlights

- **GPU acceleration** tuned for NVIDIA T4 (Google Colab)
- **Mixed-precision training** (`mixed_float16`) for faster computation
- **High-performance data pipeline** using `tf.data` with OpenCV (cv2) integration and prefetching
- **Image validation** to detect and filter corrupted images
- **Data augmentation** for improved generalization
- **Training callbacks**: early stopping and learning-rate reduction

## Results

Evaluation includes accuracy/loss metrics, confusion matrices, ROC curves with AUC, and precision/recall/F1, plus side-by-side model comparison.

| Artifact | File |
|---|---|
| Pipeline diagram | `results/pipeline_diagram.png` |
| Confusion matrices | `results/confusion_matrices.png` |
| ROC curves | `results/roc_curve.png` |
| Sample predictions | `results/sample_predictions.png` |

![Pipeline diagram](results/pipeline_diagram.png)

![Confusion matrices](results/confusion_matrices.png)

![ROC curves](results/roc_curve.png)

## Repository structure

```
.
├── notebooks/
│   └── food_freshness_analysis.ipynb   # End-to-end notebook: data prep, EDA, training, evaluation
├── results/
│   ├── pipeline_diagram.png
│   ├── confusion_matrices.png
│   ├── roc_curve.png
│   └── sample_predictions.png
├── reports/
│   ├── Project_Proposal.docx
│   ├── Project_Final_Paper.pdf
│   ├── Final_Report.pdf
│   ├── Evaluation_Report.pdf
│   ├── Project_Presentation.pdf
│   ├── Presentation_Long.pptx
│   └── Presentation_Short.pptx
├── requirements.txt
└── README.md
```

> **Note:** Trained model weights (`.keras` files, hundreds of MB) are not included in the repo because they exceed GitHub's file-size limits. Re-run the notebook to regenerate them, or host them via [Git LFS](https://git-lfs.com/) or a release if you need to distribute them.

## Getting started

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/Food-Freshness-Analysis.git
   cd Food-Freshness-Analysis
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset (see [Dataset](#dataset)) and update the dataset path in the notebook.

5. Open the notebook. For GPU acceleration, running it in **Google Colab** with a T4 runtime is recommended:

   ```bash
   jupyter notebook notebooks/food_freshness_analysis.ipynb
   ```

## Requirements

- Python 3.10+
- TensorFlow 2.19+
- OpenCV, NumPy, pandas, matplotlib, seaborn, scikit-learn, Pillow, tqdm
- A GPU environment (Google Colab T4 or local CUDA GPU) is strongly recommended for training.

## Author

Krishnarjun Lakshminarayanan — CSC 381/481, Introduction to Image Processing.

## Acknowledgements

Dataset: *Fruit and Vegetable Disease (Healthy vs Rotten)*, Muhammad Subhan, Kaggle.
