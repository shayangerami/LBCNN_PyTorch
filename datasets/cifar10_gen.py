# cifar10_gen.py
#
#  Copyright (c) 2016, Facebook, Inc.
#  All rights reserved.
#
#  This source code is licensed under the BSD-style license found in the
#  LICENSE file in the root directory of this source tree. An additional grant
#  of patent rights can be found in the PATENTS file in the same directory.
#
#  Script to compute list of CIFAR-10 data

import os
import torch
import pickle
import numpy as np

def unpickle(file):
    """Unpickle CIFAR-10 data file"""
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

def convert_to_tensor_t7(files):
    """Convert Torch .t7 files to tensor (for compatibility with original format)"""
    data = None
    labels = None
    
    for file in files:
        m = torch.load(file)
        if data is None:
            data = m['data'].t()
            labels = m['labels'].squeeze()
        else:
            data = torch.cat([data, m['data'].t()], dim=0)
            labels = torch.cat([labels, m['labels'].squeeze()])
    
    # This is *very* important. The downloaded files have labels 0-9, which do
    # not work with CrossEntropyCriterion
    labels = labels + 1
    
    return {
        'data': data.contiguous().view(-1, 3, 32, 32),
        'labels': labels,
    }

def convert_to_tensor_pickle(files):
    """Convert CIFAR-10 pickle files to tensor"""
    data_list = []
    labels_list = []
    
    for file in files:
        batch = unpickle(file)
        data_list.append(batch[b'data'])
        labels_list.extend(batch[b'labels'])
    
    data = np.vstack(data_list)
    labels = np.array(labels_list)
    
    # Reshape data to (N, C, H, W)
    data = data.reshape(-1, 3, 32, 32)
    
    # Convert to torch tensors
    # Labels need to be 1-indexed for CrossEntropy in the original code
    # But PyTorch CrossEntropyLoss expects 0-indexed, so we keep them as-is
    data = torch.from_numpy(data).float()
    labels = torch.from_numpy(labels).long()
    
    return {
        'data': data,
        'labels': labels,
    }

def exec(opt, cache_file):
    """Generate and cache CIFAR-10 dataset"""
    print(" | combining dataset into a single file")
    
    cifar_path = os.path.join(opt.data, 'cifar-10-batches-py')
    t7_path = os.path.join(opt.data, 'cifar-10-batches-t7')
    
    # Try to load from Torch .t7 format first (original format)
    if os.path.exists(t7_path):
        train_files = [
            os.path.join(t7_path, 'data_batch_1.t7'),
            os.path.join(t7_path, 'data_batch_2.t7'),
            os.path.join(t7_path, 'data_batch_3.t7'),
            os.path.join(t7_path, 'data_batch_4.t7'),
            os.path.join(t7_path, 'data_batch_5.t7'),
        ]
        test_files = [os.path.join(t7_path, 'test_batch.t7')]
        
        train_data = convert_to_tensor_t7(train_files)
        test_data = convert_to_tensor_t7(test_files)
    elif os.path.exists(cifar_path):
        # Load from pickle format (standard CIFAR-10 download)
        train_files = [
            os.path.join(cifar_path, 'data_batch_1'),
            os.path.join(cifar_path, 'data_batch_2'),
            os.path.join(cifar_path, 'data_batch_3'),
            os.path.join(cifar_path, 'data_batch_4'),
            os.path.join(cifar_path, 'data_batch_5'),
        ]
        test_files = [os.path.join(cifar_path, 'test_batch')]
        
        train_data = convert_to_tensor_pickle(train_files)
        test_data = convert_to_tensor_pickle(test_files)
    else:
        raise FileNotFoundError(
            f'CIFAR-10 data not found. Expected either:\n'
            f'  - {t7_path} (Torch format)\n'
            f'  - {cifar_path} (Python pickle format)\n'
            f'Download from: https://www.cs.toronto.edu/~kriz/cifar.html'
        )
    
    # Apply subset if requested
    if opt.subset:
        test_data['data'] = test_data['data'][:opt.tstsize]
        test_data['labels'] = test_data['labels'][:opt.tstsize]
        train_data['data'] = train_data['data'][:opt.trsize]
        train_data['labels'] = train_data['labels'][:opt.trsize]
    
    print(f" | saving CIFAR-10 dataset to {cache_file}")
    torch.save({
        'train': train_data,
        'val': test_data,
    }, cache_file)
