# create_pickle_fashionmnist.py
# This version loads decompressed Fashion-MNIST files
# (no .gz extension Mac decompressed at download) and saves them as a single pickle.
#Sebastian Lopez & Diego Bonilla

import numpy as np
import pickle

def load_images(filename):
    with open(filename, 'rb') as f:
        # Skip the 16-byte header
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28)

def load_labels(filename):
    with open(filename, 'rb') as f:
        # Skip the 8-byte header
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data


X_train = load_images("train-images-idx3-ubyte")
y_train = load_labels("train-labels-idx1-ubyte")
X_test  = load_images("t10k-images-idx3-ubyte")
y_test  = load_labels("t10k-labels-idx1-ubyte")

print("Loaded all uncompressed files:")
print("  Train:", X_train.shape, "Labels:", y_train.shape)
print("  Test :", X_test.shape,  "Labels:", y_test.shape)

# Save as pickle
with open("fashion_mnist.pkl", "wb") as f:
    pickle.dump((X_train, y_train, X_test, y_test), f)

print("\n Saved dataset to fashion_mnist.pkl successfully!")
