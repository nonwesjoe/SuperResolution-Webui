import os
from PIL import Image
import numpy as np
import cv2
import openvino as ov
from huggingface_hub import hf_hub_url

from .utils import pad_reflect, split_image_into_overlapping_patches, stich_together, \
                   unpad_image


class RealESRGAN:
    def __init__(self, scale=4):
        self.scale = scale
        
    def load_weights(self, model_path):
        core = ov.Core()
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"OpenVINO model not found at {model_path}")
            
        print(f"Loading OpenVINO model from {model_path}...")
        ov_model = core.read_model(model_path)
            
        print("Compiling OpenVINO model...")
        self.compiled_model = core.compile_model(ov_model, "CPU")
        self.infer_request = self.compiled_model.create_infer_request()
        print("OpenVINO model compiled successfully.")
        
    def predict(self, lr_image, batch_size=4, patches_size=192,
                padding=24, pad_size=15):
        scale = self.scale
        lr_image = np.array(lr_image)
        lr_image = pad_reflect(lr_image, pad_size)

        patches, p_shape = split_image_into_overlapping_patches(
            lr_image, patch_size=patches_size, padding_size=padding
        )
        img = patches.astype(np.float32) / 255.0
        img = np.transpose(img, (0, 3, 1, 2))

        res = []
        for i in range(0, img.shape[0], batch_size):
            batch = img[i:i+batch_size]
            output = self.compiled_model([batch])[0]
            res.append(output)
            
        res = np.concatenate(res, axis=0)

        sr_image = np.transpose(res, (0, 2, 3, 1))
        sr_image = np.clip(sr_image, 0, 1)
        np_sr_image = sr_image

        padded_size_scaled = tuple(np.multiply(p_shape[0:2], scale)) + (3,)
        scaled_image_shape = tuple(np.multiply(lr_image.shape[0:2], scale)) + (3,)
        np_sr_image = stich_together(
            np_sr_image, padded_image_shape=padded_size_scaled, 
            target_shape=scaled_image_shape, padding_size=padding * scale
        )
        sr_img = (np_sr_image*255).astype(np.uint8)
        sr_img = unpad_image(sr_img, pad_size*scale)
        sr_img = Image.fromarray(sr_img)

        return sr_img