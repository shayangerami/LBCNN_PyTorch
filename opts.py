# opts.py

import argparse
import os

def parse(args=None):
    home = os.path.expanduser("~")
    
    parser = argparse.ArgumentParser(description='PyTorch ResNet Training script')
    
    # ------------ General options --------------------
    parser.add_argument('--data', default=os.path.join(home, 'Dropbox/LBCNN/'), 
                        help='path to dataset')
    parser.add_argument('--dataset', default='cifar10', 
                        choices=['imagenet', 'cifar10', 'svhn', 'frgc', 'mnist'],
                        help='Options: imagenet | cifar10 | svhn | frgc | mnist')
    parser.add_argument('--manualSeed', type=int, default=3, 
                        help='Manually set RNG seed')
    parser.add_argument('--GPU', type=int, default=0, 
                        help='Default GPU to use')
    parser.add_argument('--nGPU', type=int, default=1, 
                        help='Number of GPUs to use by default')
    parser.add_argument('--backend', default='cudnn', 
                        choices=['cudnn', 'cunn'],
                        help='Options: cudnn | cunn')
    parser.add_argument('--cudnn', default='fastest', 
                        choices=['fastest', 'default', 'deterministic'],
                        help='Options: fastest | default | deterministic')
    parser.add_argument('--save', default='/media/Sauron/research/cache/LBCNN-Weights/', 
                        help='Path to save')
    
    # ------------- Data options ------------------------
    parser.add_argument('--nThreads', type=int, default=2, 
                        help='number of data loading threads')
    parser.add_argument('--subset', action='store_true', 
                        help='use subset or not')
    parser.add_argument('--trsize', type=int, default=2000, 
                        help='number of train data')
    parser.add_argument('--tstsize', type=int, default=1000, 
                        help='number of test data')
    
    # ------------- Training options --------------------
    parser.add_argument('--nEpochs', type=int, default=0, 
                        help='Number of total epochs to run')
    parser.add_argument('--epochNumber', type=int, default=1, 
                        help='Manual epoch number (useful on restarts)')
    parser.add_argument('--batchSize', type=int, default=20, 
                        help='mini-batch size (1 = pure stochastic)')
    parser.add_argument('--testOnly', action='store_true', 
                        help='Run on validation set only')
    parser.add_argument('--tenCrop', action='store_true', 
                        help='Ten-crop testing')
    parser.add_argument('--resume', default='none', 
                        help='Path to directory containing checkpoint')
    
    # ---------- Optimization options ----------------------
    parser.add_argument('--LR', type=float, default=1e-4, 
                        help='initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, 
                        help='momentum')
    parser.add_argument('--weightDecay', type=float, default=1e-4, 
                        help='weight decay')
    
    # ---------- Model options ----------------------------------
    parser.add_argument('--netType', default='resnet-dense-felix', 
                        choices=['resnet-dense-felix', 'resnet-binary-felix', 'resnet-binary', 'resnet-dense'],
                        help='Options: resnet-dense-felix | resnet-binary-felix | resnet-binary | resnet-dense')
    parser.add_argument('--depth', type=int, default=20, 
                        help='ResNet depth: 18 | 34 | 50 | 101 | ...')
    parser.add_argument('--shortcutType', default='', 
                        choices=['', 'A', 'B', 'C'],
                        help='Options: A | B | C')
    parser.add_argument('--retrain', default='none', 
                        help='Path to model to retrain with')
    parser.add_argument('--optimState', default='none', 
                        help='Path to an optimState to reload from')
    
    # ---------- Model options ----------------------------------
    parser.add_argument('--shareGradInput', action='store_true', 
                        help='Share gradInput tensors to reduce memory usage')
    parser.add_argument('--optnet', action='store_true', 
                        help='Use optnet to reduce memory usage')
    parser.add_argument('--resetClassifier', action='store_true', 
                        help='Reset the fully connected layer for fine-tuning')
    parser.add_argument('--nClasses', type=int, default=10, 
                        help='Number of classes in the dataset')
    parser.add_argument('--stride', type=int, default=1, 
                        help='Striding for Convolution, equivalent to pooling')
    parser.add_argument('--sparsity', type=float, default=0.9, 
                        help='Percentage of sparsity in pre-defined LB filters')
    parser.add_argument('--nInputPlane', type=int, default=3, 
                        help='number of input channels')
    parser.add_argument('--numChannels', type=int, default=128, 
                        help='number of intermediate channels')
    parser.add_argument('--full', type=int, default=512, 
                        help='number of hidden units in FC')
    parser.add_argument('--numWeights', type=int, default=512, 
                        help='number of fixed binary weights')
    parser.add_argument('--convSize', type=int, default=3, 
                        help='LB convolutional filter size')
    
    opt = parser.parse_args(args)
    
    # Set global sparsity
    global kSparsity
    kSparsity = opt.sparsity
    
    # Update save path
    opt.save = os.path.join(
        opt.save,
        f'{opt.dataset}_{opt.netType}_{opt.depth}_{opt.numChannels}_{opt.numWeights}_{opt.full}_{opt.sparsity}_{opt.convSize}_{opt.batchSize}'
    )
    
    # Dataset-specific settings
    if opt.dataset == 'imagenet':
        train_dir = os.path.join(opt.data, 'train')
        if not os.path.isdir(opt.data):
            raise ValueError('error: missing ImageNet data directory')
        elif not os.path.isdir(train_dir):
            raise ValueError(f'error: ImageNet missing `train` directory: {train_dir}')
        opt.shortcutType = 'B' if opt.shortcutType == '' else opt.shortcutType
        opt.nEpochs = 1000 if opt.nEpochs == 0 else opt.nEpochs
        opt.nClasses = 1000
    elif opt.dataset == 'cifar10':
        opt.shortcutType = 'A' if opt.shortcutType == '' else opt.shortcutType
        opt.nEpochs = 1000 if opt.nEpochs == 0 else opt.nEpochs
        opt.nClasses = 10
        opt.nInputPlane = 3
        opt.view = 6 * 6
    elif opt.dataset == 'svhn':
        opt.shortcutType = 'A' if opt.shortcutType == '' else opt.shortcutType
        opt.nEpochs = 1000 if opt.nEpochs == 0 else opt.nEpochs
        opt.nClasses = 10
        opt.nInputPlane = 3
        opt.view = 6 * 6
    elif opt.dataset == 'mnist':
        opt.shortcutType = 'A' if opt.shortcutType == '' else opt.shortcutType
        opt.nEpochs = 1000 if opt.nEpochs == 0 else opt.nEpochs
        opt.nClasses = 10
        opt.nInputPlane = 1
        opt.view = 6 * 6
    elif opt.dataset == 'frgc':
        opt.shortcutType = 'A' if opt.shortcutType == '' else opt.shortcutType
        opt.nEpochs = 1000 if opt.nEpochs == 0 else opt.nEpochs
        opt.nClasses = 466
        opt.nInputPlane = 1
        opt.view = 6 * 6
    else:
        raise ValueError(f'unknown dataset: {opt.dataset}')
    
    if opt.resetClassifier:
        if opt.nClasses == 0:
            raise ValueError('-nClasses required when resetClassifier is set')
    
    if opt.shareGradInput and opt.optnet:
        raise ValueError('error: cannot use both -shareGradInput and -optnet')
    
    return opt

# Global sparsity variable
kSparsity = 0.9
