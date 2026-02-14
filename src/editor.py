from diffusers import AutoPipelineForInpainting
import torch
from PIL import Image

class ImageEditor:
    def __init__(self):
        self.pipe = AutoPipelineForInpainting.from_pretrained("diffusers/stable-diffusion-xl-1.0-inpainting-0.1", torch_dtype=torch.float16,variant="fp16")
        self.pipe=self.pipe.to("cuda")
    def edit(self, image,mask,prompt):
        #image: original image (PIL)
        # mask: black and white mask (PIL)
        output = self.pipe(
            prompt=prompt,
            image=image,
            mask_image=mask,
            strength=0.65, 
            guidance_scale=7.5,
        ).images[0]
        return output