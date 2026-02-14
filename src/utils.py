import numpy as np
import cv2
from PIL import Image, ImageFilter

def prepare_mask(mask_array, dilation_iter=3, blur_radius=5):
    mask_uint8 = (mask_array.astype('uint8')) * 255
    
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(mask_uint8, kernel, iterations=dilation_iter)
    mask_pil = Image.fromarray(dilated_mask)
    smooth_mask = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    
    return smooth_mask

def resize_image_to_1024(image):
    return image.resize((1024, 1024), Image.LANCZOS)

def save_debug_masks(image_pil, mask_array, output_dir="outputs"):
    image_cv = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    mask_uint8 = (mask_array.astype('uint8')) * 255
    cv2.imwrite(f"{output_dir}/mask_raw.png", mask_uint8)

    overlay = image_cv.copy()
    overlay[mask_array >0 ] = [0,0,255]

    debug_overlay = cv2.addWeighted(overlay, 0.5, image_cv, 0.5, 0)
    cv2.imwrite(f"{output_dir}/debug_overlay.png", debug_overlay)

    print("Debug masks saved to outputs/")
