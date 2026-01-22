# models/__init__.py
#
#  Copyright (c) 2016, Facebook, Inc.
#  All rights reserved.
#
#  This source code is licensed under the BSD-style license found in the
#  LICENSE file in the root directory of this source tree. An additional grant
#  of patent rights can be found in the PATENTS file in the same directory.
#
#  Generic model creating code. For the specific ResNet model see
#  models/resnet.py

import os
import torch
import torch.nn as nn

def setup(opt, checkpoint=None):
    """
    Set up model and criterion.
    
    Args:
        opt: Options namespace
        checkpoint: Previous checkpoint dict, if resuming
        
    Returns:
        model: The neural network model
        criterion: The loss criterion
    """
    device = torch.device(f'cuda:{opt.GPU}' if torch.cuda.is_available() else 'cpu')
    
    if checkpoint is not None:
        model_path = os.path.join(opt.resume, checkpoint['modelFile'])
        assert os.path.isfile(model_path), f'Saved model not found: {model_path}'
        print(f'=> Resuming model from {model_path}')
        model = torch.load(model_path)
    elif opt.retrain != 'none':
        assert os.path.isfile(opt.retrain), f'File not found: {opt.retrain}'
        print(f'Loading model from file: {opt.retrain}')
        model = torch.load(opt.retrain)
    else:
        print(f'=> Creating model from file: models/{opt.netType}.py')
        if opt.netType == 'resnet-binary-felix':
            from models.resnet_binary_felix import createModel
        elif opt.netType == 'resnet-dense-felix':
            from models.resnet_dense_felix import createModel
        else:
            raise ValueError(f'Unknown network type: {opt.netType}')
        model = createModel(opt)
    
    # Handle DataParallel
    if isinstance(model, nn.DataParallel):
        model = model.module
    
    # For resetting the classifier when fine-tuning on a different Dataset
    if opt.resetClassifier and checkpoint is None:
        print(f' => Replacing classifier with {opt.nClasses}-way classifier')
        # Get the last linear layer
        if hasattr(model, 'fc'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, opt.nClasses)
            model.fc.bias.data.zero_()
    
    # Set the CUDNN flags
    if opt.cudnn == 'fastest':
        torch.backends.cudnn.fastest = True
        torch.backends.cudnn.benchmark = True
    elif opt.cudnn == 'deterministic':
        torch.backends.cudnn.deterministic = True
    
    # Wrap the model with DataParallel, if using more than one GPU
    if opt.nGPU > 1:
        gpu_ids = list(range(opt.nGPU))
        model = nn.DataParallel(model, device_ids=gpu_ids)
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    
    return model, criterion
