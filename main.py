# main.py

import os
import sys
import math
import torch
import random
import numpy as np

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from opts import parse
from dataloader import create as create_dataloaders
from models import setup as setup_model
from train import Trainer
from checkpoints import latest, save

def main():
    # Parse command line arguments
    opt = parse()
    
    # Set random seeds for reproducibility
    torch.manual_seed(opt.manualSeed)
    random.seed(opt.manualSeed)
    np.random.seed(opt.manualSeed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(opt.manualSeed)
        torch.cuda.manual_seed_all(opt.manualSeed)
    
    # Set default tensor type
    torch.set_default_tensor_type('torch.FloatTensor')
    
    # Set number of threads
    torch.set_num_threads(1)
    
    # Load previous checkpoint, if it exists
    checkpoint, optimState = latest(opt)
    
    # Create model
    model, criterion = setup_model(opt, checkpoint)
    
    # Data loading
    trainLoader, valLoader = create_dataloaders(opt)
    
    # The trainer handles the training loop and evaluation on validation set
    trainer = Trainer(model, criterion, opt, optimState)
    
    if opt.testOnly:
        top1Err, top5Err, _ = trainer.test(0, valLoader)
        print(f' * Results top1: {top1Err:6.3f}  top5: {top5Err:6.3f}')
        return
    
    startEpoch = checkpoint['epoch'] + 1 if checkpoint else opt.epochNumber
    bestTop1 = math.inf
    bestTop5 = math.inf
    
    # Create save directory
    os.makedirs(opt.save, exist_ok=True)
    
    # Log files for accuracy and error
    acc_log_path = os.path.join(opt.save, 'accuracy.log')
    err_log_path = os.path.join(opt.save, 'error.log')
    
    for epoch in range(startEpoch, opt.nEpochs + 1):
        # Train for a single epoch
        trainTop1, trainTop5, trainLoss = trainer.train(epoch, trainLoader)
        
        # Run model on validation set
        testTop1, testTop5, testLoss = trainer.test(epoch, valLoader)
        
        bestModel = False
        if testTop1 < bestTop1:
            bestModel = True
            bestTop1 = testTop1
            bestTop5 = testTop5
            print(f' * Best model  {testTop1}  {testTop5}')
        
        # Save checkpoint
        save(opt, epoch, model, trainer.optimState, bestModel)
        
        # Update accuracy logger
        with open(acc_log_path, 'a') as f:
            f.write(f'{epoch},{trainTop1:.4f},{testTop1:.4f}\n')
        
        # Update error logger
        with open(err_log_path, 'a') as f:
            f.write(f'{epoch},{trainLoss:.4f},{testLoss:.4f}\n')
    
    print(f' * Finished top1: {bestTop1:6.3f}  top5: {bestTop5:6.3f}')


if __name__ == '__main__':
    main()
