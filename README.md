# Landmark Image Classification with CNNs (PyTorch)

This project implements an end-to-end image classification pipeline using **PyTorch**, focused on recognizing landmarks from images.  
It includes both **CNNs trained from scratch** and **transfer learning**, along with data preprocessing, augmentation, model evaluation, and deployment using TorchScript.

---

## 📌 Project Overview

The goal of this project is to build and evaluate convolutional neural networks capable of classifying landmark images.  
The pipeline covers the full machine learning workflow:

- Data preprocessing and augmentation
- CNN architecture design
- Training and validation
- Model evaluation on a held-out test set
- Model export for inference and deployment
- A simple interactive app for predictions

---

## 🧠 Model Architecture

The final CNN architecture consists of:
- Five convolutional blocks with increasing channel depth (32 → 512)
- ReLU activations and Batch Normalization for stable training
- MaxPooling layers for spatial downsampling
- Fully connected classifier layers with Dropout for regularization

This design balances model capacity and generalization while remaining computationally efficient.

---

## 🖼️ Data Preprocessing & Augmentation

Images are preprocessed as follows:

- Resized to **256×256**
- Cropped to **224×224** for model input
- Normalized using the dataset’s mean and standard deviation

To improve generalization, the training set uses data augmentation:
- Random cropping
- Random horizontal flipping
- RandAugment with moderate magnitude

Validation and test sets use deterministic transforms only.

---

## 📊 Results

- The trained model achieves **~70% test accuracy**
- Confusion matrix analysis shows strong performance on frequently represented classes
- Exported TorchScript model produces consistent inference results

---

## 🚀 Model Export & Inference

The trained model is wrapped in a `Predictor` class and exported using **TorchScript**, making it fully standalone.

This allows the model to be:
- Loaded without access to training code
- Used for inference in external applications
- Easily deployed in production settings

---

## 🧪 Simple App

A minimal interactive app is included to:
- Upload an image
- Display the top-5 predicted landmark classes
- Show model confidence scores

---

## 🛠️ Tech Stack

- Python
- PyTorch
- TorchVision
- NumPy
- Matplotlib
- Jupyter Notebook

---
