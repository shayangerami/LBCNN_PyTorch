# random_binary_convolution.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RandomBinaryConvolution(nn.Module):
    """
    Random Binary Convolution layer.
    
    This layer uses fixed sparse pre-defined binary convolutional filters
    that are not updated during the training process.
    """
    
    def __init__(self, nInputPlane, nOutputPlane, kW, kH, dW=1, dH=1, padW=0, padH=0, sparsity=0.9):
        super(RandomBinaryConvolution, self).__init__()
        
        self.nInputPlane = nInputPlane
        self.nOutputPlane = nOutputPlane
        self.kW = kW
        self.kH = kH
        self.dW = dW
        self.dH = dH
        self.padW = padW
        self.padH = padH
        self.sparsity = sparsity
        
        # Register weight as a buffer (not a parameter) so it won't be updated
        self.register_buffer('weight', torch.zeros(nOutputPlane, nInputPlane, kH, kW))
        
        # Initialize with random binary values
        self.reset()
    
    def reset(self):
        """Initialize weights with sparse random binary values (-1, 0, 1)"""
        numElements = self.nInputPlane * self.nOutputPlane * self.kW * self.kH
        
        # Flatten weight tensor
        weight_flat = torch.zeros(numElements)
        
        # Get random indices based on sparsity
        num_nonzero = int(math.floor(self.sparsity * numElements))
        indices = torch.randperm(numElements)[:num_nonzero]
        
        # Set random binary values (-1 or 1) at selected indices
        for idx in indices:
            weight_flat[idx] = torch.bernoulli(torch.tensor(0.5)) * 2 - 1
        
        # Reshape weight tensor
        self.weight = weight_flat.view(self.nOutputPlane, self.nInputPlane, self.kH, self.kW)
    
    def forward(self, input):
        return F.conv2d(input, self.weight, bias=None, 
                       stride=(self.dH, self.dW), 
                       padding=(self.padH, self.padW))
    
    def __repr__(self):
        return (f'RandomBinaryConvolution({self.nInputPlane}, {self.nOutputPlane}, '
                f'kernel_size=({self.kH}, {self.kW}), stride=({self.dH}, {self.dW}), '
                f'padding=({self.padH}, {self.padW}), sparsity={self.sparsity})')
