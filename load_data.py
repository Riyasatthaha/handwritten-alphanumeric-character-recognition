"""
load_data.py

Loads the complete handwritten character dataset,
preprocesses every image, and prepares it for training.
"""
import time
import os
import numpy as np

from preprocess import preprocess_image

from sklearn.preprocessing import LabelEncoder


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(dataset_path, image_size=(64, 64)):
    """
    Load all images from the dataset.

    Parameters
    ----------
    dataset_path : str

    image_size : tuple

    Returns
    -------
    X : numpy.ndarray
        Feature matrix

    y : numpy.ndarray
        Encoded labels

    label_encoder : LabelEncoder
    """

    start_time = time.time()

    X = []
    y = []

    loaded_images = 0
    skipped_images = 0

    label_encoder = LabelEncoder()

    # Get all class folders
    class_names = sorted(os.listdir(dataset_path))

    print(f"\nFound {len(class_names)} classes.\n")

    for class_name in class_names:

        class_folder = os.path.join(dataset_path, class_name)

        # Skip files if any
        if not os.path.isdir(class_folder):
            continue

        print(f"Processing class : {class_name}")

        image_files = sorted(os.listdir(class_folder))

        for image_file in image_files:

            image_path = os.path.join(
                class_folder,
                image_file
            )

            try:

                image = preprocess_image(
                    image_path,
                    image_size
                )

                # Flatten image
                feature_vector = image.flatten()

                X.append(feature_vector)

                # Convert folder names like "A_caps" -> "A"
                if class_name.endswith("_caps"):
                    display_label = class_name.replace("_caps", "")
                else:
                    display_label = class_name

                y.append(display_label)

                loaded_images += 1


            except Exception as e:

                skipped_images += 1

                print(f"Skipped : {image_file}")

                print(e)

    X = np.array(X, dtype=np.float32)

    y = np.array(y)

    # Encode labels
    y = label_encoder.fit_transform(y)

    end_time = time.time()

    print("\n==============================")
    print("Dataset Summary")
    print("==============================")

    print(f"Images Loaded : {loaded_images}")
    print(f"Images Skipped: {skipped_images}")
    print(f"Processing Time : {end_time - start_time:.2f} seconds")
    print(f"Dataset Size : {X.nbytes / (1024 * 1024):.2f} MB")
    print("==============================\n")

    return X, y, label_encoder


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    DATASET_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train"

    X, y, encoder = load_dataset(DATASET_PATH)

    print("\nDataset Loaded Successfully\n")

    print("Feature Matrix Shape :", X.shape)

    print("Label Shape :", y.shape)

    print("Feature Vector Length :", X.shape[1])

    print("Number of Classes :", len(encoder.classes_))

    print("\nClasses :")

    print(encoder.classes_)