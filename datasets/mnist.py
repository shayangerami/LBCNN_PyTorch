# mnist.py

import os
import math
import torch
from torch.utils.data import Dataset
from datasets import transforms as t

class MNISTDataset(Dataset):
    """MNIST Dataset"""
    
    def __init__(self, imageInfo, opt, split):
        assert split in imageInfo, split
        self.imageInfo = imageInfo[split]
        self.split = split
        self.opt = opt
        
        # Compute or load mean/std
        self.meanstd = self._compute_meanstd(opt)
        self.imageInfo['meanstd'] = self.meanstd
        self.preprocess_fn = self._get_preprocess()
    
    def _compute_meanstd(self, opt):
        """Compute or load mean and std from cache"""
        meanstd_cache = os.path.join(opt.save, 'meanCache.pt')
        
        if os.path.exists(meanstd_cache):
            meanstd = torch.load(meanstd_cache)
            print('Loaded mean and std from cache.')
            return meanstd
        
        print('Computing mean and std...')
        n_samples = min(10000, self.imageInfo['data'].size(0))
        n_channels = self.imageInfo['data'].size(1)
        
        print(f'Estimating the mean (per-channel, shared for all pixels) over {n_samples} randomly sampled training images')
        
        mean_estimate = [0.0] * n_channels
        for i in range(n_samples):
            img = self.imageInfo['data'][i]
            for j in range(n_channels):
                mean_estimate[j] += img[j].mean().item()
        
        for j in range(n_channels):
            mean_estimate[j] /= n_samples
        
        print(f'Estimating the std (per-channel, shared for all pixels) over {n_samples} randomly sampled training images')
        
        std_estimate = [0.0] * n_channels
        for i in range(n_samples):
            img = self.imageInfo['data'][i]
            for j in range(n_channels):
                std_estimate[j] += img[j].std().item()
        
        for j in range(n_channels):
            std_estimate[j] /= n_samples
        
        meanstd = {
            'mean': mean_estimate,
            'std': std_estimate,
        }
        
        os.makedirs(opt.save, exist_ok=True)
        torch.save(meanstd, meanstd_cache)
        
        return meanstd
    
    def __getitem__(self, i):
        image = self.imageInfo['data'][i].float()
        label = self.imageInfo['labels'][i]
        
        # Apply preprocessing
        image = self.preprocess_fn(image)
        
        return image, label
    
    def __len__(self):
        return self.imageInfo['data'].size(0)
    
    def _get_preprocess(self):
        """Get preprocessing transform"""
        if self.split == 'train':
            return t.Compose([
                t.GrayNormalize(self.meanstd),
                t.RandomCrop(32, 4),
            ])
        elif self.split == 'val':
            return t.GrayNormalize(self.meanstd)
        else:
            raise ValueError(f'invalid split: {self.split}')
    
    def preprocess(self):
        """Return preprocessing function (for compatibility)"""
        return self._get_preprocess()
    
    def get(self, i):
        """Get raw sample without preprocessing (for compatibility)"""
        image = self.imageInfo['data'][i].float()
        label = self.imageInfo['labels'][i]
        return {'input': image, 'target': label}
    
    def size(self):
        """Return dataset size (for compatibility)"""
        return len(self)
