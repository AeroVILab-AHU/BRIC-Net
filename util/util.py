
from __future__ import print_function
import os
import numpy as np
import torch
from PIL import Image

def tensor2im(input_image, imtype=np.uint8, transfer2white=True):

    if not isinstance(input_image, np.ndarray):
        if isinstance(input_image, torch.Tensor):
            image_tensor = input_image.data
        else:
            return input_image
        image_numpy = image_tensor[0].cpu().float().numpy()

        is_mask = (image_numpy.shape[0] == 1)
        min_val = image_numpy.min()
        max_val = image_numpy.max()


        if min_val < -0.1:
            image_numpy = (np.transpose(image_numpy, (1, 2, 0)) + 1) / 2.0 * 255.0
        else:
            image_numpy = np.transpose(image_numpy, (1, 2, 0)) * 255.0


        if image_numpy.shape[2] != 1 and transfer2white:

            black_pixels = np.all(image_numpy < 1.0, axis=2)
            image_numpy[black_pixels] = 255.0


        if image_numpy.shape[2] == 1:
            image_numpy = np.tile(image_numpy, (1, 1, 3))

    else:
        image_numpy = input_image

    return image_numpy.astype(imtype)

def save_image(image_numpy, image_path, aspect_ratio=1.0):

    image_pil = Image.fromarray(image_numpy)
    h, w, _ = image_numpy.shape

    if aspect_ratio > 1.0:
        image_pil = image_pil.resize((h, int(w * aspect_ratio)), Image.BICUBIC)
    if aspect_ratio < 1.0:
        image_pil = image_pil.resize((int(h / aspect_ratio), w), Image.BICUBIC)
    image_pil.save(image_path)

def mkdirs(paths):

    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)

def mkdir(path):

    if not os.path.exists(path):
        os.makedirs(path)

def print_numpy(x, val=True, shp=False):

    x = x.astype(np.float64)
    if shp:
        print("shape,", x.shape)
    if val:
        x = x.flatten()
        print(
            "mean = %3.3f, min = %3.3f, max = %3.3f, median = %3.3f, std=%3.3f"
            % (np.mean(x), np.min(x), np.max(x), np.median(x), np.std(x))
        )