import numpy as np
from PIL import Image
from mask_generator import MaskGenerator
from editor import ImageEditor
from utils import prepare_mask, resize_image_to_1024


mg = MaskGenerator()
editor = ImageEditor() 
raw_image = Image.open("inputs/cat-outdoors-1024x1024.webp").convert("RGB")
image_1024 = resize_image_to_1024(raw_image)
mask_raw = mg.generator(np.array(image_1024), input_point=[512, 512], input_label=1)
from utils import save_debug_masks
save_debug_masks(image_1024, mask_raw)
processed_mask = prepare_mask(mask_raw)

result = editor.edit(image_1024, processed_mask, "change the color of the cat's fur (masked region) from black to orange")
result.save("outputs/final_edit.png")