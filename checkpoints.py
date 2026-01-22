# checkpoints.py

import os
import copy
import torch

def latest(opt):
    """
    Load the latest checkpoint if it exists.
    
    Args:
        opt: Options namespace
        
    Returns:
        checkpoint: Dict with epoch, modelFile, optimFile or None
        optimState: Optimizer state dict or None
    """
    if opt.resume == 'none':
        return None, None
    
    latest_path = os.path.join(opt.resume, 'latest.pt')
    if not os.path.isfile(latest_path):
        return None, None
    
    print(f'=> Loading checkpoint {latest_path}')
    latest = torch.load(latest_path)
    optim_path = os.path.join(opt.resume, latest['optimFile'])
    optimState = torch.load(optim_path)
    
    return latest, optimState


def save(opt, epoch, model, optimState, bestModel):
    """
    Save a checkpoint.
    
    Args:
        opt: Options namespace
        epoch: Current epoch number
        model: Model to save
        optimState: Optimizer state dict
        bestModel: Whether this is the best model so far
    """
    # Create save directory if it doesn't exist
    os.makedirs(opt.save, exist_ok=True)
    
    # Handle DataParallel
    if isinstance(model, torch.nn.DataParallel):
        model_to_save = model.module
    else:
        model_to_save = model
    
    # Deep copy and move to CPU
    model_to_save = copy.deepcopy(model_to_save).cpu()
    
    model_file = f'model_{epoch}.pt'
    optim_file = f'optimState_{epoch}.pt'
    
    torch.save(model_to_save, os.path.join(opt.save, model_file))
    torch.save(optimState, os.path.join(opt.save, optim_file))
    torch.save({
        'epoch': epoch,
        'modelFile': model_file,
        'optimFile': optim_file,
    }, os.path.join(opt.save, 'latest.pt'))
    
    print("Deleting old models from disk")
    old_model_file = os.path.join(opt.save, f'model_{epoch-2}.pt')
    old_optim_file = os.path.join(opt.save, f'optimState_{epoch-2}.pt')
    
    if os.path.exists(old_model_file):
        os.remove(old_model_file)
    if os.path.exists(old_optim_file):
        os.remove(old_optim_file)
    
    print("Saving model to disk")
    if bestModel:
        torch.save(model_to_save, os.path.join(opt.save, 'model_best.pt'))
