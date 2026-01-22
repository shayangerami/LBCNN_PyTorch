# svhn_gen.py

import os
import torch
import numpy as np
from scipy.io import loadmat

def load_svhn_t7(files):
    """Load SVHN from Torch .t7 format"""
    data = None
    labels = None
    
    for file in files:
        m = torch.load(file)
        data = m['X'].transpose(2, 3)  # Transpose to match expected format
        labels = m['y'][0]
    
    data = data.float()
    
    return {
        'data': data.contiguous().view(-1, 3, 32, 32),
        'labels': labels,
    }

def load_svhn_mat(files):
    """Load SVHN from MATLAB .mat format"""
    data = None
    labels = None
    
    for file in files:
        mat = loadmat(file)
        # SVHN .mat files have 'X' with shape (32, 32, 3, N) and 'y' with shape (N, 1)
        X = mat['X']  # (32, 32, 3, N)
        y = mat['y'].flatten()  # (N,)
        
        # Transpose to (N, 3, 32, 32)
        X = np.transpose(X, (3, 2, 0, 1))
        
        if data is None:
            data = X
            labels = y
        else:
            data = np.concatenate([data, X], axis=0)
            labels = np.concatenate([labels, y])
    
    # SVHN labels are 1-10, where 10 represents '0'
    # Convert to 0-9 for PyTorch CrossEntropyLoss
    labels = labels - 1
    labels[labels == -1] = 9  # Handle the case where label was 10 (digit 0)
    
    data = torch.from_numpy(data).float()
    labels = torch.from_numpy(labels).long()
    
    return {
        'data': data,
        'labels': labels,
    }

def exec(opt, cache_file):
    """Generate and cache SVHN dataset"""
    print(" | combining dataset into a single file")
    
    svhn_t7_path = os.path.join(opt.data, 'svhn')
    svhn_mat_path = os.path.join(opt.data, 'svhn')
    
    # Try to load from Torch .t7 format first (original format)
    train_t7 = os.path.join(svhn_t7_path, 'train_32x32.t7')
    test_t7 = os.path.join(svhn_t7_path, 'test_32x32.t7')
    
    # Also check for .mat format
    train_mat = os.path.join(svhn_mat_path, 'train_32x32.mat')
    test_mat = os.path.join(svhn_mat_path, 'test_32x32.mat')
    
    if os.path.exists(train_t7) and os.path.exists(test_t7):
        train_data = load_svhn_t7([train_t7])
        test_data = load_svhn_t7([test_t7])
    elif os.path.exists(train_mat) and os.path.exists(test_mat):
        train_data = load_svhn_mat([train_mat])
        test_data = load_svhn_mat([test_mat])
    else:
        raise FileNotFoundError(
            f'SVHN data not found. Expected either:\n'
            f'  - {svhn_t7_path}/train_32x32.t7 and test_32x32.t7 (Torch format)\n'
            f'  - {svhn_mat_path}/train_32x32.mat and test_32x32.mat (MATLAB format)\n'
            f'Download from: http://ufldl.stanford.edu/housenumbers/'
        )
    
    print(f" | saving SVHN dataset to {cache_file}")
    torch.save({
        'train': train_data,
        'val': test_data,
    }, cache_file)
