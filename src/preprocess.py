import cv2
import numpy as np

def to_grayscale(img):
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def apply_smoothing(img, kernel_size=(5, 5)):
    return cv2.GaussianBlur(img, kernel_size, 0)

def segment_object(img_gray, is_synthetic=True):
    """
    Segments the object from the background.
    Returns a binary mask (255 for object, 0 for background).
    """
    if is_synthetic:
        # Simple threshold for black object on white background
        # Object is dark (< 128)
        _, mask = cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY_INV)
    else:
        # Otsu's thresholding for real images (assumes bimodal histogram)
        _, mask = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to clean noise
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # Close small holes
        
    return mask
