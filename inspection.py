import os
import cv2
from collections import Counter

# =====================================================
# CHANGE THIS PATH
# =====================================================
DATASET_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train"

# =====================================================

image_extensions = (".png", ".jpg", ".jpeg", ".bmp")

total_images = 0
class_counts = Counter()
image_shapes = Counter()
image_channels = Counter()
file_extensions = Counter()

corrupted = []

print("=" * 60)
print("Inspecting Dataset...")
print("=" * 60)

for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    image_files = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(image_extensions)
    ]

    class_counts[class_name] = len(image_files)

    for image_name in image_files:

        total_images += 1

        image_path = os.path.join(class_path, image_name)

        img = cv2.imread(image_path)

        if img is None:
            corrupted.append(image_path)
            continue

        h, w = img.shape[:2]
        image_shapes[(h, w)] += 1

        if len(img.shape) == 2:
            image_channels["Grayscale"] += 1
        else:
            image_channels[f"{img.shape[2]} Channels"] += 1

        ext = os.path.splitext(image_name)[1].lower()
        file_extensions[ext] += 1

print("\nDataset Summary")
print("-" * 60)

print(f"Number of Classes : {len(class_counts)}")
print(f"Total Images      : {total_images}")

print("\nImages Per Class")
print("-" * 60)

for cls, count in class_counts.items():
    print(f"{cls:>8} : {count}")

print("\nUnique Image Sizes")
print("-" * 60)

for size, count in image_shapes.items():
    print(f"{size} : {count}")

print("\nImage Channels")
print("-" * 60)

for ch, count in image_channels.items():
    print(f"{ch} : {count}")

print("\nFile Extensions")
print("-" * 60)

for ext, count in file_extensions.items():
    print(f"{ext} : {count}")

print("\nCorrupted Images")
print("-" * 60)

if corrupted:
    print(f"Found {len(corrupted)} corrupted images")
    for img in corrupted[:20]:
        print(img)
else:
    print("None")

print("\nInspection Complete.")