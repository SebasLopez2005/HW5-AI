# CS3368 – Homework 5: Fashion-MNIST (from .gz files)
# Author: <Your Name>
# Instructor: Dr. Juan Carlos Rojas
# ------------------------------------

import gzip
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# --- Replace TensorFlow loader with this ---
def load_images(filename):
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28)

def load_labels(filename):
    with gzip.open(filename, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data

# --- Adjust paths to where your .gz files are saved ---
# Example: "./data/train-images-idx3-ubyte.gz" if they’re inside a folder named "data"
X_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")
X_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

print("Train images:", X_train.shape, "Train labels:", y_train.shape)
print("Test images:", X_test.shape, "Test labels:", y_test.shape)

# --- Flatten and normalize for scikit-learn ---
X_train = X_train.reshape((X_train.shape[0], -1)).astype(np.float32) / 255.0
X_test = X_test.reshape((X_test.shape[0], -1)).astype(np.float32) / 255.0

# Combine and re-split so we can standardize properly
X = np.concatenate([X_train, X_test], axis=0)
y = np.concatenate([y_train, y_test], axis=0)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=10000, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=5000, random_state=42, stratify=y_temp)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_val_std = scaler.transform(X_val)
X_test_std = scaler.transform(X_test)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
