
import os
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import models
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from mymodel import MAMQ
import cv2

import cv2
import numpy as np
import torch



def main():
    model = MAMQ()
    ckpt = torch.load("", map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    image_dir = ""
    output_dir_r = "./results/"
    os.makedirs(output_dir_r, exist_ok=True)

    image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for img_file in image_files:

        image_path = os.path.join(image_dir, img_file)
        image = Image.open(image_path).convert('RGB')
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0)
        with torch.no_grad():
            edge_mask = torch.randn(1, 1, 512, 512)
            mask=torch.randn(1, 1, 512, 512)

            output_dict = model(input_batch, edge_mask,mask)
            result = output_dict['pred_mask']

            result = result.squeeze().cpu().numpy()
            result = (result > 0.5).astype(np.uint8) * 255

            result = Image.fromarray(result)
            result.save(os.path.join(output_dir_r, "qma_"+img_file))





if __name__ == '__main__':
    main()
