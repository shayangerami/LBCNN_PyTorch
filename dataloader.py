# dataloader.py

import torch
from torch.utils.data import DataLoader
import datasets

class DataLoaderWrapper:
    """Wrapper around PyTorch DataLoader for compatibility with original Torch interface"""
    
    def __init__(self, dataset, opt, split):
        self.dataset = dataset
        self.opt = opt
        self.split = split
        
        self.nCrops = 10 if (split == 'val' and opt.tenCrop) else 1
        self.batch_size = opt.batchSize // self.nCrops
        
        self.loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=(split == 'train'),
            num_workers=opt.nThreads,
            pin_memory=True,
            drop_last=False,
        )
    
    def size(self):
        """Return number of batches"""
        return len(self.loader)
    
    def __len__(self):
        return len(self.loader)
    
    def run(self):
        """
        Generator that yields (batch_idx, sample) tuples.
        
        This mimics the original Torch dataloader interface.
        """
        for n, (input, target) in enumerate(self.loader, 1):
            sample = {
                'input': input,
                'target': target,
            }
            yield n, sample
    
    def __iter__(self):
        """Direct iteration over loader"""
        return iter(self.loader)


def create(opt):
    """
    Create train and val data loaders.
    
    Args:
        opt: Options namespace
        
    Returns:
        trainLoader: Training data loader
        valLoader: Validation data loader
    """
    loaders = []
    
    for split in ['train', 'val']:
        dataset = datasets.create(opt, split)
        loader = DataLoaderWrapper(dataset, opt, split)
        loaders.append(loader)
    
    return loaders[0], loaders[1]
