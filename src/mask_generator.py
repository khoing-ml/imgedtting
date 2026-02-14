import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor

class MaskGenerator:
    def __init__(self, checkpoint="models/sam_vit_l.pth"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry["vit_l"](checkpoint=checkpoint)
        sam.to(device=device) 
        self.predictor = SamPredictor(sam) # pass model to predictor

    def generator(self, image, input_point, input_label):
        # input_point: (x,y) coordinates
        # input_label: 1 for foreground, 0 for background
        self.predictor.set_image(image)
        masks, scores, logits = self.predictor.predict(
            point_coords=np.array([input_point]),
            point_labels=np.array([input_label]),
            multimask_output=False,
        )
        return masks[0]