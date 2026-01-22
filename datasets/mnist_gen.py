# mnist_gen.py

import os
import torch
import gzip
import numpy as np
from PIL import Image

def load_mnist_t7(files):
    """Load MNIST from Torch .t7 format"""
    data = None
    labels = None
    
    for file in files:
        f = torch.load(file)
        data = f['data'].float()
        labels = f['labels']
    
    return {
        'data': data.contiguous().view(-1, 1, 32, 32),
        'labels': labels,
    }

def load_mnist_raw(data_path):
    """Load MNIST from raw format (idx-ubyte files)"""
    
    def read_idx(filename):
        """Read IDX file format"""
        with gzip.open(filename, 'rb') as f:
            # Read magic number
            magic = int.from_bytes(f.read(4), 'big')
            
            # Read dimensions
            if magic == 2051:  # Images
                num_images = int.from_bytes(f.read(4), 'big')
                rows = int.from_bytes(f.read(4), 'big')
                cols = int.from_bytes(f.read(4), 'big')
                data = np.frombuffer(f.read(), dtype=np.uint8)
                return data.reshape(num_images, rows, cols)
            elif magic == 2049:  # Labels
                num_labels = int.from_bytes(f.read(4), 'big')
                return np.frombuffer(f.read(), dtype=np.uint8)
    
    # Try to load gzipped files
    train_images_path = os.path.join(data_path, 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(data_path, 'train-labels-idx1-ubyte.gz')
    test_images_path = os.path.join(data_path, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(data_path, 't10k-labels-idx1-ubyte.gz')
    
    if not os.path.exists(train_images_path):
        return None
    
    train_images = read_idx(train_images_path)
    train_labels = read_idx(train_labels_path)
    test_images = read_idx(test_images_path)
    test_labels = read_idx(test_labels_path)
    
    # Resize to 32x32 and convert to tensor
    def resize_images(images):
        resized = []
        for img in images:
            pil_img = Image.fromarray(img)
            pil_img = pil_img.resize((32, 32), Image.BILINEAR)
            resized.append(np.array(pil_img))
        return np.array(resized)
    
    train_images = resize_images(train_images)
    test_images = resize_images(test_images)
    
    # Convert to tensors
    train_data = torch.from_numpy(train_images).float().unsqueeze(1)
    train_labels = torch.from_numpy(train_labels.astype(np.int64))
    test_data = torch.from_numpy(test_images).float().unsqueeze(1)
    test_labels = torch.from_numpy(test_labels.astype(np.int64))
    
    return {
        'train': {'data': train_data, 'labels': train_labels},
        'test': {'data': test_data, 'labels': test_labels},
    }

def exec(opt, cache_file):
    """Generate and cache MNIST dataset"""
    print(" | combining dataset into a single file")
    
    mnist_t7_path = os.path.join(opt.data, 'mnist')
    mnist_raw_path = os.path.join(opt.data, 'MNIST', 'raw')
    
    # Try to load from Torch .t7 format first (original format)
    train_t7 = os.path.join(mnist_t7_path, 'train_32x32.t7')
    test_t7 = os.path.join(mnist_t7_path, 'test_32x32.t7')
    
    if os.path.exists(train_t7) and os.path.exists(test_t7):
        train_data = load_mnist_t7([train_t7])
        test_data = load_mnist_t7([test_t7])
    elif os.path.exists(mnist_raw_path):
        # Load from raw format
        data = load_mnist_raw(mnist_raw_path)
        if data is None:
            raise FileNotFoundError(f'MNIST data not found in {mnist_raw_path}')
        train_data = data['train']
        test_data = data['test']
    else:
        raise FileNotFoundError(
            f'MNIST data not found. Expected either:\n'
            f'  - {mnist_t7_path}/train_32x32.t7 and test_32x32.t7 (Torch format)\n'
            f'  - {mnist_raw_path}/ with idx files (raw format)\n'
            f'You can use torchvision.datasets.MNIST to download the data.'
        )
    
    print(f" | saving MNIST dataset to {cache_file}")
    torch.save({
        'train': train_data,
        'val': test_data,
    }, cache_file)
