# CS3368 – Homework 5
# Fashion-MNIST Linear & Softmax Regression
# By Sebastian Lopez
# Based on example by Dr. Juan Carlos Rojas

import pickle
import numpy as np
import matplotlib.pyplot as plt
import sklearn.preprocessing
import sklearn.linear_model
from sklearn.metrics import classification_report, accuracy_score

# Part 1: Load and prepare input data
with open("fashion_mnist.pkl", "rb") as f:
    train_data, train_labels, test_data, test_labels = pickle.load(f)

print("Dataset loaded:")
print("Train:", train_data.shape, train_labels.shape)
print("Test :", test_data.shape, test_labels.shape)

train_data = train_data.reshape(train_data.shape[0], -1)
test_data = test_data.reshape(test_data.shape[0], -1)

maxval = train_data.max()
train_data = train_data / maxval
test_data = test_data / maxval

encoder = sklearn.preprocessing.OneHotEncoder(categories='auto', sparse_output=False)
train_labels_onehot = encoder.fit_transform(train_labels.reshape(-1, 1))
test_labels_onehot = encoder.transform(test_labels.reshape(-1, 1))
num_classes = len(encoder.categories_[0])

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Part 3: Linear Regression classifier
print("\nTraining Linear Regression model...")
model = sklearn.linear_model.LinearRegression()
model.fit(train_data, train_labels_onehot)
print("Training complete.")

pred_proba = model.predict(test_data)
pred = np.argmax(pred_proba, axis=1).astype("uint8")

acc = accuracy_score(test_labels, pred)
print(f"\nTest accuracy (Linear Regression): {acc*100:.2f}%\n")
print("Classification report:\n")
print(classification_report(test_labels, pred, target_names=class_names, digits=4))

print("Min coef:", np.min(model.coef_))
print("Max coef:", np.max(model.coef_))
print("Coef mean:", np.mean(model.coef_))
print("Coef stddev:", np.std(model.coef_))

hist, bins = np.histogram(model.coef_, 500)
center = (bins[:-1] + bins[1:]) / 2
width = np.diff(bins)
plt.bar(center, hist, align='center', width=width)
plt.title("Coefficient Values Distribution (Linear Regression)")
plt.xlabel("Coefficient value")
plt.ylabel("Frequency")
plt.show()

for n in range(num_classes):
    coef_img = model.coef_[n].reshape(28, 28)
    coef_img = np.clip(coef_img, -0.1, 0.1)
    plt.figure()
    plt.imshow(coef_img, cmap="RdYlGn", vmin=-0.1, vmax=0.1)
    plt.title(f"Linear Regression Coefficients (Class {n}: {class_names[n]})")
    plt.colorbar()
plt.show()

# Part 4: Softmax Regression
print("\nTraining Softmax Regression model (LogisticRegression)...")
softmax = sklearn.linear_model.LogisticRegression(
    multi_class="multinomial", solver="lbfgs", max_iter=200, n_jobs=-1
)
softmax.fit(train_data, train_labels.ravel())
pred_softmax = softmax.predict(test_data)

acc_softmax = accuracy_score(test_labels, pred_softmax)
print(f"\nTest accuracy (Softmax Regression): {acc_softmax*100:.2f}%\n")
print("Classification report:\n")
print(classification_report(test_labels, pred_softmax, target_names=class_names, digits=4))

# Part 5: Misclassified samples
mis_idx = np.where(pred_softmax != test_labels)[0]
print(f"\nMisclassified examples: {len(mis_idx)} / {len(test_labels)}")

num_to_show = 12
idxs = np.random.default_rng(42).choice(mis_idx, size=num_to_show, replace=False)

plt.figure(figsize=(12, 8))
for i, idx in enumerate(idxs):
    plt.subplot(3, 4, i+1)
    plt.imshow(test_data[idx].reshape(28, 28), cmap="gray")
    plt.title(f"T: {class_names[test_labels[idx]]}\nP: {class_names[pred_softmax[idx]]}")
    plt.axis("off")
plt.suptitle("Misclassified Examples (Softmax Regression)")
plt.tight_layout()
plt.show()
