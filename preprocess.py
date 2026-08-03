"""
preprocess.py

This module contains all preprocessing functions required to prepare
a handwritten character image for machine learning.
"""
import cv2
import numpy as np


# ============================================================
# 1. LOAD IMAGE
# ============================================================

def load_image(image_path):
    """
    Load an image from disk.

    Parameters
    ----------
    image_path : str
        Path to the image.

    Returns
    -------
    numpy.ndarray
        Image in BGR format.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(f"Could not load image:\n{image_path}")

    return image


# ============================================================
# 2. CONVERT TO GRAYSCALE
# ============================================================

def convert_to_grayscale(image):
    """
    Convert BGR image to grayscale.

    Parameters
    ----------
    image : numpy.ndarray

    Returns
    -------
    numpy.ndarray
        Grayscale image.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return gray


# ============================================================
# 3. CROP CHARACTER
# ============================================================

def crop_character(gray_image):
    """
    Crop the handwritten character, add padding,
    and make the image square while preserving
    the aspect ratio.
    """

    # Invert so handwriting becomes white
    inverted = cv2.bitwise_not(gray_image)

    # Find all foreground pixels
    coords = cv2.findNonZero(inverted)

    if coords is None:
        return gray_image

    # Bounding box around character
    x, y, w, h = cv2.boundingRect(coords)

    # -----------------------------
    # Add padding
    # -----------------------------
    padding = 20

    x = max(x - padding, 0)
    y = max(y - padding, 0)

    w = min(w + 2 * padding, gray_image.shape[1] - x)
    h = min(h + 2 * padding, gray_image.shape[0] - y)

    cropped = gray_image[y:y+h, x:x+w]

    # -----------------------------
    # Make image square
    # -----------------------------
    height, width = cropped.shape

    size = max(height, width)

    square = np.full((size, size), 255, dtype=np.uint8)

    y_offset = (size - height) // 2
    x_offset = (size - width) // 2

    square[
        y_offset:y_offset + height,
        x_offset:x_offset + width
    ] = cropped

    return square

# ============================================================
# 4. RESIZE IMAGE
# ============================================================

def resize_image(image, size=(64, 64)):
    """
    Resize image.

    Parameters
    ----------
    image : numpy.ndarray

    size : tuple

    Returns
    -------
    numpy.ndarray
    """

    resized = cv2.resize(
        image,
        size,
        interpolation=cv2.INTER_AREA
    )

    return resized


# ============================================================
# 5. NORMALIZE PIXEL VALUES
# ============================================================

def normalize_image(image):
    """
    Normalize pixels from [0,255] to [0,1]

    Returns
    -------
    float32 image
    """

    image = image.astype(np.float32)

    image = image / 255.0

    return image


# ============================================================
# 6. COMPLETE PREPROCESSING PIPELINE
# ============================================================

def preprocess_image(image_path, size=(64, 64)):
    """
    Complete preprocessing pipeline.

    Parameters
    ----------
    image_path : str

    Returns
    -------
    numpy.ndarray
        Processed image
    """

    image = load_image(image_path)

    gray = convert_to_grayscale(image)

    cropped = crop_character(gray)

    resized = resize_image(cropped, size)

    normalized = normalize_image(resized)

    return normalized


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    IMAGE_PATH = r"C:\Users\riyas\Downloads\archive (5)\handwritten-english-characters-and-digits\combined_folder\train\k\k.017.png"

    processed = preprocess_image(IMAGE_PATH)

    print("Shape :", processed.shape)
    print("Data Type :", processed.dtype)
    print("Minimum :", processed.min())
    print("Maximum :", processed.max())

    display = cv2.resize(
        processed,
        (400, 400),
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imshow("Processed Image", display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()