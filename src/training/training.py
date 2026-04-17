"""
Combined training module - concatenation of all files in src/training
Includes: early_stopping, trainer, train orchestration
"""

import sys
import torch
import torch.optim as optim
from pathlib import Path
import yaml
import argparse
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.001, mode: str = 'max', verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        if mode == 'max':
            self.monitor_op = np.greater
            self.best_score = -np.inf
        else:
            self.monitor_op = np.less
            self.best_score = np.inf

    def __call__(self, score: float) -> bool:
        if self.monitor_op(score - self.min_delta, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f"EarlyStopping: Score improved to {score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"EarlyStopping: Triggered! Best score: {self.best_score:.4f}")
        return self.early_stop

    def reset(self):
        self.counter = 0
        self.early_stop = False
        if self.mode == 'max':
            self.best_score = -np.inf
        else:
            self.best_score = np.inf


from .early_stopping import EarlyStopping if False else None

class Trainer:
    def __init__(self, model: torch.nn.Module, train_loader, val_loader, criterion, optimizer, scheduler, config: dict, device: str = 'cuda'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.use_amp = config['training']['mixed_precision']
        self.scaler = GradScaler() if self.use_amp else None
        self.gradient_clip = config['training']['gradient_clip']
        if config['early_stopping']['enabled']:
            self.early_stopping = EarlyStopping(patience=config['early_stopping']['patience'], min_delta=config['early_stopping']['min_delta'], mode=config['early_stopping']['mode'])
        else:
            self.early_stopping = None
        self.checkpoint_dir = Path(config['checkpointing']['save_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(config['logging']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if config['logging']['tensorboard']:
            self.writer = SummaryWriter(log_dir=self.log_dir)
        else:
            self.writer = None
        self.current_epoch = 0
        self.best_val_score = -np.inf
        self.train_losses = []
        self.val_losses = []
        self.val_scores = []

    def train_epoch(self, epoch: int):
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    losses = self.criterion(outputs, labels)
                    loss = losses['total_loss']
                self.scaler.scale(loss).backward()
                if self.gradient_clip:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                losses = self.criterion(outputs, labels)
                loss = losses['total_loss']
                loss.backward()
                if self.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                self.optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs['severity_logits'], 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix({'loss': loss.item(), 'lr': self.optimizer.param_groups[0]['lr']})
            if self.writer and batch_idx % self.config['logging']['print_frequency'] == 0:
                global_step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/batch_loss', loss.item(), global_step)
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        return {'loss': epoch_loss, 'accuracy': epoch_acc}

    def validate(self, epoch: int):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                losses = self.criterion(outputs, labels)
                running_loss += losses['total_loss'].item()
                _, predicted = torch.max(outputs['severity_logits'], 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        val_loss = running_loss / len(self.val_loader)
        val_acc = accuracy_score(all_labels, all_preds)
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        return {'loss': val_loss, 'accuracy': val_acc, 'precision': val_precision, 'recall': val_recall, 'f1_score': val_f1}

    def train(self, num_epochs: int):
        print("="*80)
        print(f"STARTING TRAINING")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Epochs: {num_epochs}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("="*80)
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            start_time = time.time()
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch+1}/{num_epochs} - {epoch_time:.2f}s")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val F1: {val_metrics['f1_score']:.4f} | Val Precision: {val_metrics['precision']:.4f} | Val Recall: {val_metrics['recall']:.4f}")
            if self.writer:
                self.writer.add_scalar('train/epoch_loss', train_metrics['loss'], epoch)
                self.writer.add_scalar('train/epoch_acc', train_metrics['accuracy'], epoch)
                self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
                self.writer.add_scalar('val/accuracy', val_metrics['accuracy'], epoch)
                self.writer.add_scalar('val/f1_score', val_metrics['f1_score'], epoch)
                self.writer.add_scalar('learning_rate', self.optimizer.param_groups[0]['lr'], epoch)
            if val_metrics['f1_score'] > self.best_val_score:
                self.best_val_score = val_metrics['f1_score']
                self.save_checkpoint(epoch, val_metrics, is_best=True)
                print(f"  ✓ Best model saved (F1: {val_metrics['f1_score']:.4f})")
            if (epoch + 1) % self.config['checkpointing']['save_frequency'] == 0:
                self.save_checkpoint(epoch, val_metrics, is_best=False)
            if self.early_stopping:
                if self.early_stopping(val_metrics['f1_score']):
                    print(f"\nEarly stopping triggered at epoch {epoch+1}")
                    break
        print("\n" + "="*80)
        print(f"TRAINING COMPLETE!")
        print(f"Best Val F1 Score: {self.best_val_score:.4f}")
        print("="*80)
        if self.writer:
            self.writer.close()

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        checkpoint = {'epoch': epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None, 'metrics': metrics, 'config': self.config}
        if is_best:
            path = self.checkpoint_dir / 'best_model.pth'
        else:
            path = self.checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth'
        torch.save(checkpoint, path)
        if not is_best:
            checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pth'))
            if len(checkpoints) > self.config['checkpointing']['keep_last_n']:
                for ckpt in checkpoints[:-self.config['checkpointing']['keep_last_n']]:
                    ckpt.unlink()

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        print(f"Checkpoint loaded from epoch {self.current_epoch}")


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_optimizer(model, config):
    optimizer_config = config['training']['optimizer']
    if optimizer_config['type'] == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=optimizer_config['lr'], weight_decay=optimizer_config['weight_decay'], betas=optimizer_config['betas'], eps=optimizer_config['eps'])
    elif optimizer_config['type'] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=optimizer_config['lr'], weight_decay=optimizer_config['weight_decay'])
    elif optimizer_config['type'] == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=optimizer_config['lr'], momentum=0.9, weight_decay=optimizer_config['weight_decay'])
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_config['type']}")
    return optimizer


def create_scheduler(optimizer, config):
    scheduler_config = config['training']['scheduler']
    if scheduler_config['type'] == 'CosineAnnealingWarmRestarts':
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=scheduler_config['T_0'], T_mult=scheduler_config['T_mult'], eta_min=scheduler_config['eta_min'])
    elif scheduler_config['type'] == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif scheduler_config['type'] == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=10, factor=0.1)
    else:
        scheduler = None
    return scheduler


__all__ = ['EarlyStopping', 'Trainer', 'load_config', 'create_optimizer', 'create_scheduler']
