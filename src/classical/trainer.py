"""
Training utilities for classical trajectory prediction models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from typing import Optional, Callable, Dict, List
import numpy as np
from tqdm import tqdm


class TrajectoryDataset(Dataset):
    """
    PyTorch Dataset for trajectory data.
    
    Args:
        sequences: Input sequences of shape (n_samples, seq_len, n_features)
        targets: Target positions of shape (n_samples, output_dim)
    """
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int):
        return self.sequences[idx], self.targets[idx]


class Trainer:
    """
    Trainer class for trajectory prediction models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.criterion = nn.MSELoss()
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_ade': [],
            'val_ade': []
        }
        
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_ade = 0.0
        n_batches = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for sequences, targets in pbar:
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Handle different model outputs
            if isinstance(self.model, nn.Module):
                output = self.model(sequences)
                if isinstance(output, tuple):
                    output = output[0]
            
            # Compute loss
            loss = self.criterion(output, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            ade = torch.mean(torch.norm(output - targets, dim=1)).item()
            total_ade += ade
            n_batches += 1
            
            pbar.set_postfix({'loss': loss.item(), 'ADE': ade})
        
        avg_loss = total_loss / n_batches
        avg_ade = total_ade / n_batches
        
        return {'loss': avg_loss, 'ade': avg_ade}
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        total_ade = 0.0
        total_fde = 0.0
        n_batches = 0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                output = self.model(sequences)
                if isinstance(output, tuple):
                    output = output[0]
                
                # Compute metrics
                loss = self.criterion(output, targets)
                total_loss += loss.item()
                
                # Average Displacement Error (ADE)
                ade = torch.mean(torch.norm(output - targets, dim=1)).item()
                total_ade += ade
                
                # Final Displacement Error (FDE)
                fde = torch.mean(torch.norm(output - targets, dim=1)).item()
                total_fde += fde
                
                n_batches += 1
        
        avg_loss = total_loss / n_batches
        avg_ade = total_ade / n_batches
        avg_fde = total_fde / n_batches
        
        return {'loss': avg_loss, 'ade': avg_ade, 'fde': avg_fde}
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            early_stopping_patience: Patience for early stopping
            save_path: Path to save best model
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_ade'].append(train_metrics['ade'])
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train ADE: {train_metrics['ade']:.4f}")
            
            # Validation
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_ade'].append(val_metrics['ade'])
                
                print(f"Val Loss: {val_metrics['loss']:.4f}, "
                      f"Val ADE: {val_metrics['ade']:.4f}, "
                      f"Val FDE: {val_metrics['fde']:.4f}")
                
                # Early stopping
                if val_metrics['loss'] < best_val_loss:
                    best_val_loss = val_metrics['loss']
                    patience_counter = 0
                    
                    if save_path:
                        self.save_model(save_path)
                        print(f"Model saved to {save_path}")
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        print("\nTraining completed!")
        return self.history
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, path)
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)


def compute_trajectory_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    """
    Compute standard trajectory prediction metrics.
    
    Args:
        predictions: Predicted trajectories of shape (n_samples, n_points, 2)
        targets: Ground truth trajectories of shape (n_samples, n_points, 2)
        
    Returns:
        Dictionary with metrics (ADE, FDE)
    """
    # Average Displacement Error
    distances = np.linalg.norm(predictions - targets, axis=2)
    ade = np.mean(distances)
    
    # Final Displacement Error
    fde = np.mean(distances[:, -1])
    
    return {
        'ADE': ade,
        'FDE': fde
    }
