import os
import cv2
import matplotlib.pyplot as plt
import random

DATASET_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train"

classes = sorted([
    d for d in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, d))
])

plt.figure(figsize=(15, 10))

for i, cls in enumerate(classes[:25]):   # Show first 25 classes

    folder = os.path.join(DATASET_PATH, cls)

    images = os.listdir(folder)

    img_path = os.path.join(folder, random.choice(images))

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(5, 5, i + 1)
    plt.imshow(img)
    plt.title(cls)
    plt.axis("off")

plt.tight_layout()
plt.show()