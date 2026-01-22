# resnet_binary_felix.py

import torch
import torch.nn as nn
import math
from random_binary_convolution import RandomBinaryConvolution

class BasicBlock(nn.Module):
    """Basic residual block with Random Binary Convolution"""
    
    def __init__(self, nChIn, nChOut, sz, sparsity=0.9):
        super(BasicBlock, self).__init__()
        
        padding = (sz - 1) // 2
        
        self.bn = nn.BatchNorm2d(nChIn)
        self.conv_binary = RandomBinaryConvolution(
            nChIn, nChOut, sz, sz, 1, 1, padding, padding, sparsity=sparsity
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv1x1 = nn.Conv2d(nChOut, nChIn, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        identity = x
        
        out = self.bn(x)
        out = self.conv_binary(out)
        out = self.relu(out)
        out = self.conv1x1(out)
        
        out = out + identity
        return out


class ResNetBinaryFelix(nn.Module):
    """ResNet with Binary Convolution layers (LBCNN)"""
    
    def __init__(self, opt):
        super(ResNetBinaryFelix, self).__init__()
        
        sz = opt.convSize
        nInputPlane = opt.nInputPlane
        nChIn = opt.numChannels
        nChOut = opt.numWeights
        depth = opt.depth
        nClasses = opt.nClasses
        full = opt.full
        view = opt.view
        sparsity = opt.sparsity
        
        # Initial convolution
        self.conv1 = nn.Conv2d(nInputPlane, nChIn, kernel_size=sz, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(nChIn)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Residual blocks
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(BasicBlock(nChIn, nChOut, sz, sparsity))
        
        # Average pooling
        self.avgpool = nn.AvgPool2d(kernel_size=5, stride=5)
        
        # Fully connected layers
        self.view_size = nChIn * view
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(self.view_size, full)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(full, nClasses)
    
    def forward(self, x):
        # Initial conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        # Residual blocks
        for block in self.blocks:
            x = block(x)
        
        # Pooling and flatten
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.dropout1(x)
        x = self.fc1(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        
        return x


def createModel(opt):
    """Create and return the ResNet Binary Felix model"""
    model = ResNetBinaryFelix(opt)
    return model
