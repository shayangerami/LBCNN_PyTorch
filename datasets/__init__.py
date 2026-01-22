# datasets/__init__.py
#
#  Copyright (c) 2016, Facebook, Inc.
#  All rights reserved.
#
#  This source code is licensed under the BSD-style license found in the
#  LICENSE file in the root directory of this source tree. An additional grant
#  of patent rights can be found in the PATENTS file in the same directory.
#
#  ImageNet and CIFAR-10 datasets
#

import os
import torch

def isvalid(opt, cache_path):
    """Check if cached dataset is valid"""
    if not os.path.exists(cache_path):
        return False
    try:
        image_info = torch.load(cache_path)
        if 'basedir' in image_info and image_info['basedir'] != opt.data:
            return False
        return True
    except:
        return False

def create(opt, split):
    """
    Create dataset for the given split.
    
    Args:
        opt: Options namespace
        split: 'train' or 'val'
        
    Returns:
        Dataset instance
    """
    cache_path = os.path.join(opt.save, f'{opt.dataset}.pt')
    
    if not os.path.exists(cache_path) or not isvalid(opt, cache_path):
        os.makedirs(opt.save, exist_ok=True)
        
        if opt.dataset == 'cifar10':
            from datasets.cifar10_gen import exec as gen_exec
        elif opt.dataset == 'mnist':
            from datasets.mnist_gen import exec as gen_exec
        elif opt.dataset == 'svhn':
            from datasets.svhn_gen import exec as gen_exec
        else:
            raise ValueError(f'Unknown dataset: {opt.dataset}')
        
        gen_exec(opt, cache_path)
    
    image_info = torch.load(cache_path)
    
    if opt.dataset == 'cifar10':
        from datasets.cifar10 import CIFAR10Dataset
        return CIFAR10Dataset(image_info, opt, split)
    elif opt.dataset == 'mnist':
        from datasets.mnist import MNISTDataset
        return MNISTDataset(image_info, opt, split)
    elif opt.dataset == 'svhn':
        from datasets.svhn import SVHNDataset
        return SVHNDataset(image_info, opt, split)
    else:
        raise ValueError(f'Unknown dataset: {opt.dataset}')
