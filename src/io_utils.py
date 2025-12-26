import cv2
import os

def load_image(path):
    """Loads an image from path. Raises error if not found."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found at {path}")
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Failed to read image at {path}")
    return img

def save_image(path, img):
    """Saves an image to path. Creates directories if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)
