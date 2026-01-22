# train.py

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

class Trainer:
    """Handles training loop and evaluation"""
    
    def __init__(self, model, criterion, opt, optimState=None):
        self.model = model
        self.criterion = criterion
        self.opt = opt
        
        # Set up device
        self.device = torch.device(f'cuda:{opt.GPU}' if torch.cuda.is_available() else 'cpu')
        
        # Set up optimizer
        if optimState is not None:
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=optimState.get('learningRate', opt.LR),
                momentum=opt.momentum,
                weight_decay=opt.weightDecay,
                nesterov=True,
            )
            # Load optimizer state if available
            if 'state_dict' in optimState:
                self.optimizer.load_state_dict(optimState['state_dict'])
        else:
            self.optimizer = optim.SGD(
                model.parameters(),
                lr=opt.LR,
                momentum=opt.momentum,
                weight_decay=opt.weightDecay,
                nesterov=True,
            )
        
        self.optimState = {
            'learningRate': opt.LR,
            'learningRateDecay': 0.0,
            'momentum': opt.momentum,
            'nesterov': True,
            'dampening': 0.0,
            'weightDecay': opt.weightDecay,
        }
        
        # Create log directory
        os.makedirs(opt.save, exist_ok=True)
        
        # Initialize loggers
        self.train_log_path = os.path.join(opt.save, 'train.log')
        self.test_log_path = os.path.join(opt.save, 'test.log')
    
    def train(self, epoch, dataloader):
        """Train the model for a single epoch"""
        # Update learning rate
        lr = self.learning_rate(epoch)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        
        # Switch to train mode
        self.model.train()
        
        train_size = dataloader.size()
        end = time.time()
        
        pbar = tqdm(dataloader.run(), total=train_size, 
                    desc=f'Epoch {epoch} [Train]',
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        
        for n, sample in pbar:
            data_time.update(time.time() - end)
            
            input = sample['input'].to(self.device)
            target = sample['target'].to(self.device)
            
            # Compute output
            output = self.model(input)
            loss = self.criterion(output, target)
            
            # Compute gradients and update
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Measure accuracy
            prec1, prec5 = self.compute_score(output.detach().cpu(), sample['target'], 1)
            
            losses.update(loss.item(), input.size(0))
            top1.update(prec1, input.size(0))
            top5.update(prec5, input.size(0))
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'top1': f'{top1.avg:.2f}', 'top5': f'{top5.avg:.2f}'})
        
        pbar.close()
        print(f'Train Epoch {epoch}: Loss={losses.avg:.4f}, Top1={top1.avg:.2f}%, Top5={top5.avg:.2f}%')
        
        # Log results
        with open(self.train_log_path, 'a') as f:
            f.write(f'{epoch},{top1.avg:.4f},{top5.avg:.4f},{losses.avg:.4f}\n')
        
        return top1.avg, top5.avg, losses.avg
    
    def test(self, epoch, dataloader):
        """Evaluate the model on validation set"""
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        
        # Switch to evaluate mode
        self.model.eval()
        
        n_crops = 10 if self.opt.tenCrop else 1
        size = dataloader.size()
        end = time.time()
        
        pbar = tqdm(dataloader.run(), total=size,
                    desc=f'Epoch {epoch} [Val]  ',
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        with torch.no_grad():
            for n, sample in pbar:
                data_time.update(time.time() - end)
                
                input = sample['input'].to(self.device)
                target = sample['target'].to(self.device)
                
                # Compute output
                output = self.model(input)
                loss = self.criterion(output, target)
                
                # Measure accuracy
                prec1, prec5 = self.compute_score(output.cpu(), sample['target'], n_crops)
                
                losses.update(loss.item(), input.size(0))
                top1.update(prec1, input.size(0))
                top5.update(prec5, input.size(0))
                
                batch_time.update(time.time() - end)
                end = time.time()
                
                pbar.set_postfix({'loss': f'{losses.avg:.4f}', 'top1': f'{top1.avg:.2f}', 'top5': f'{top5.avg:.2f}'})
        
        pbar.close()
        
        # Switch back to train mode
        self.model.train()
        
        # Log results
        with open(self.test_log_path, 'a') as f:
            f.write(f'{epoch},{top1.avg:.4f},{top5.avg:.4f},{losses.avg:.4f}\n')
        
        print(f'Val   Epoch {epoch}: Loss={losses.avg:.4f}, Top1={top1.avg:.2f}%, Top5={top5.avg:.2f}%\n')
        
        return top1.avg, top5.avg, losses.avg
    
    def compute_score(self, output, target, n_crops=1):
        """Compute top-1 and top-5 accuracy"""
        if n_crops > 1:
            # Sum over crops
            output = output.view(output.size(0) // n_crops, n_crops, output.size(1))
            output = output.sum(dim=1)
        
        batch_size = output.size(0)
        
        # Get top-k predictions
        _, pred = output.sort(dim=1, descending=True)
        
        # Find which predictions match the target
        target = target.view(batch_size, 1).expand_as(pred)
        correct = pred.eq(target)
        
        # Top-1 accuracy
        top1 = correct[:, :1].sum().float() / batch_size * 100
        
        # Top-5 accuracy
        k = min(5, correct.size(1))
        top5 = correct[:, :k].sum().float() / batch_size * 100
        
        return top1.item(), top5.item()
    
    def learning_rate(self, epoch):
        """Compute learning rate based on epoch"""
        decay = 0
        if self.opt.dataset == 'imagenet':
            decay = (epoch - 1) // 30
        elif self.opt.dataset == 'cifar10':
            if epoch >= 101:
                decay = 2
            elif epoch >= 91:
                decay = 1.5
            elif epoch >= 81:
                decay = 1
            else:
                decay = 0
        
        return self.opt.LR * (0.1 ** decay)


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
