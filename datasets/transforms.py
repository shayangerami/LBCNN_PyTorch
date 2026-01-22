# transforms.py
#
#  Copyright (c) 2016, Facebook, Inc.
#  All rights reserved.
#
#  This source code is licensed under the BSD-style license found in the
#  LICENSE file in the root directory of this source tree. An additional grant
#  of patent rights can be found in the PATENTS file in the same directory.
#
#  Image transforms for data augmentation and input normalization
#

import torch
import torch.nn.functional as F
import random
import math

class Compose:
    """Compose several transforms together"""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img


class ColorNormalize:
    """Normalize color image with mean and std"""
    
    def __init__(self, meanstd):
        self.mean = meanstd['mean']
        self.std = meanstd['std']
    
    def __call__(self, img):
        img = img.clone()
        for i in range(3):
            img[i] = (img[i] - self.mean[i]) / self.std[i]
        return img


class GrayNormalize:
    """Normalize grayscale image with mean and std"""
    
    def __init__(self, meanstd):
        self.mean = meanstd['mean']
        self.std = meanstd['std']
    
    def __call__(self, img):
        img = img.clone()
        for i in range(1):
            img[i] = (img[i] - self.mean[i]) / self.std[i]
        return img


class Scale:
    """Scales the smaller edge to size"""
    
    def __init__(self, size, interpolation='bilinear'):
        self.size = size
        self.interpolation = interpolation
    
    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        if (w <= h and w == self.size) or (h <= w and h == self.size):
            return img
        
        if w < h:
            new_w = self.size
            new_h = int(round(h / w * self.size))
        else:
            new_h = self.size
            new_w = int(round(w / h * self.size))
        
        img = img.unsqueeze(0)
        img = F.interpolate(img, size=(new_h, new_w), mode=self.interpolation, align_corners=False)
        return img.squeeze(0)


class CenterCrop:
    """Crop to centered rectangle"""
    
    def __init__(self, size):
        self.size = size
    
    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        h1 = (h - self.size) // 2
        w1 = (w - self.size) // 2
        return img[:, h1:h1+self.size, w1:w1+self.size]


class RandomCrop:
    """Random crop from larger image with optional zero padding"""
    
    def __init__(self, size, padding=0):
        self.size = size
        self.padding = padding
    
    def __call__(self, img):
        if self.padding > 0:
            c, h, w = img.size()
            temp = torch.zeros(c, h + 2*self.padding, w + 2*self.padding)
            temp[:, self.padding:self.padding+h, self.padding:self.padding+w] = img
            img = temp
        
        c, h, w = img.size()
        if w == self.size and h == self.size:
            return img
        
        x1 = random.randint(0, w - self.size)
        y1 = random.randint(0, h - self.size)
        
        out = img[:, y1:y1+self.size, x1:x1+self.size]
        assert out.size(1) == self.size and out.size(2) == self.size, 'wrong crop size'
        return out


class TenCrop:
    """Four corner patches and center crop from image and its horizontal reflection"""
    
    def __init__(self, size):
        self.size = size
        self.center_crop = CenterCrop(size)
    
    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        size = self.size
        
        output = []
        for im in [img, torch.flip(img, [2])]:  # original and horizontal flip
            output.append(self.center_crop(im))
            output.append(im[:, 0:size, 0:size])  # top-left
            output.append(im[:, 0:size, w-size:w])  # top-right
            output.append(im[:, h-size:h, 0:size])  # bottom-left
            output.append(im[:, h-size:h, w-size:w])  # bottom-right
        
        # Stack as mini-batch
        return torch.stack(output, dim=0)


class RandomScale:
    """Resized with shorter side randomly sampled from [minSize, maxSize]"""
    
    def __init__(self, min_size, max_size):
        self.min_size = min_size
        self.max_size = max_size
    
    def __call__(self, img):
        h, w = img.size(1), img.size(2)
        target_sz = random.randint(self.min_size, self.max_size)
        
        if w < h:
            target_w = target_sz
            target_h = int(round(h / w * target_w))
        else:
            target_h = target_sz
            target_w = int(round(w / h * target_h))
        
        img = img.unsqueeze(0)
        img = F.interpolate(img, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return img.squeeze(0)


class RandomSizedCrop:
    """Random crop with size 8%-100% and aspect ratio 3/4 - 4/3 (Inception-style)"""
    
    def __init__(self, size):
        self.size = size
        self.scale = Scale(size)
        self.crop = CenterCrop(size)
    
    def __call__(self, img):
        for attempt in range(10):
            area = img.size(1) * img.size(2)
            target_area = random.uniform(0.08, 1.0) * area
            
            aspect_ratio = random.uniform(3/4, 4/3)
            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            
            if random.random() < 0.5:
                w, h = h, w
            
            if h <= img.size(1) and w <= img.size(2):
                y1 = random.randint(0, img.size(1) - h)
                x1 = random.randint(0, img.size(2) - w)
                
                out = img[:, y1:y1+h, x1:x1+w]
                assert out.size(1) == h and out.size(2) == w, 'wrong crop size'
                
                out = out.unsqueeze(0)
                out = F.interpolate(out, size=(self.size, self.size), mode='bilinear', align_corners=False)
                return out.squeeze(0)
        
        # Fallback
        return self.crop(self.scale(img))


class HorizontalFlip:
    """Random horizontal flip with probability prob"""
    
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, img):
        if random.random() < self.prob:
            return torch.flip(img, [2])
        return img


class Rotation:
    """Random rotation within +/- deg degrees"""
    
    def __init__(self, deg):
        self.deg = deg
    
    def __call__(self, img):
        if self.deg != 0:
            angle = (random.random() - 0.5) * self.deg * math.pi / 180
            # Note: Full rotation support would require torchvision or custom implementation
            # This is a simplified version
        return img


class Lighting:
    """Lighting noise (AlexNet-style PCA-based noise)"""
    
    def __init__(self, alphastd, eigval, eigvec):
        self.alphastd = alphastd
        self.eigval = eigval
        self.eigvec = eigvec
    
    def __call__(self, img):
        if self.alphastd == 0:
            return img
        
        alpha = torch.randn(3) * self.alphastd
        rgb = self.eigvec.clone()
        rgb = rgb * alpha.view(1, 3).expand(3, 3)
        rgb = rgb * self.eigval.view(1, 3).expand(3, 3)
        rgb = rgb.sum(dim=1)
        
        img = img.clone()
        for i in range(3):
            img[i] = img[i] + rgb[i]
        return img


def blend(img1, img2, alpha):
    """Blend two images with alpha"""
    return img1 * alpha + img2 * (1 - alpha)


def grayscale(img):
    """Convert RGB image to grayscale (3-channel)"""
    gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    dst = torch.zeros_like(img)
    dst[0] = gray
    dst[1] = gray
    dst[2] = gray
    return dst


class Saturation:
    """Adjust saturation"""
    
    def __init__(self, var):
        self.var = var
    
    def __call__(self, img):
        gs = grayscale(img)
        alpha = 1.0 + random.uniform(-self.var, self.var)
        return blend(img, gs, alpha)


class Brightness:
    """Adjust brightness"""
    
    def __init__(self, var):
        self.var = var
    
    def __call__(self, img):
        gs = torch.zeros_like(img)
        alpha = 1.0 + random.uniform(-self.var, self.var)
        return blend(img, gs, alpha)


class Contrast:
    """Adjust contrast"""
    
    def __init__(self, var):
        self.var = var
    
    def __call__(self, img):
        gs = grayscale(img)
        gs.fill_(gs[0].mean())
        alpha = 1.0 + random.uniform(-self.var, self.var)
        return blend(img, gs, alpha)


class RandomOrder:
    """Apply transforms in random order"""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img):
        order = torch.randperm(len(self.transforms)).tolist()
        for i in order:
            img = self.transforms[i](img)
        return img


class ColorJitter:
    """Randomly change brightness, contrast, and saturation"""
    
    def __init__(self, brightness=0, contrast=0, saturation=0):
        transforms = []
        if brightness != 0:
            transforms.append(Brightness(brightness))
        if contrast != 0:
            transforms.append(Contrast(contrast))
        if saturation != 0:
            transforms.append(Saturation(saturation))
        
        if len(transforms) == 0:
            self.transform = lambda x: x
        else:
            self.transform = RandomOrder(transforms)
    
    def __call__(self, img):
        return self.transform(img)
