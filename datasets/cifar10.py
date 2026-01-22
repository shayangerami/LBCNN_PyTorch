# cifar10.py

import torch
from torch.utils.data import Dataset
from datasets import transforms as t

class CIFAR10Dataset(Dataset):
    """CIFAR-10 Dataset"""
    
    meanstd = {
        'mean': [125.3, 123.0, 113.9],
        'std': [63.0, 62.1, 66.7],
    }
    
    def __init__(self, imageInfo, opt, split):
        assert split in imageInfo, split
        self.imageInfo = imageInfo[split]
        self.split = split
        self.preprocess_fn = self._get_preprocess()
    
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
                t.ColorNormalize(self.meanstd),
                t.HorizontalFlip(0.5),
                t.RandomCrop(32, 4),
            ])
        elif self.split == 'val':
            return t.ColorNormalize(self.meanstd)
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
