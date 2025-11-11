"""
Training procedures for DMA models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from .regressor import T2ToSpectralRegressor
from .vae import ConditionalVAE
from ..config import DMAConfig


class ModelTrainer:
    """Unified training interface for DMA models"""
    
    def __init__(self, config: Optional[DMAConfig] = None):
        """
        Initialize trainer
        
        Args:
            config: DMA configuration object
        """
        self.config = config or DMAConfig()
        self.device = self.config.get_device()
        
    def train_regressor(self,
                       t2_values: np.ndarray,
                       spectral_functions: np.ndarray,
                       validation_split: float = 0.2,
                       save_path: Optional[Path] = None,
                       plot_progress: bool = True) -> Dict:
        """
        Train T₂ → J(ω) regressor
        
        Args:
            t2_values: (N,) array of T₂ measurements in seconds
            spectral_functions: (N, num_frequencies) array of J(ω)
            validation_split: Fraction for validation
            save_path: Where to save trained model
            plot_progress: Whether to plot training curves
            
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*60}")
        print(f"Training T₂ → J(ω) Regressor")
        print(f"{'='*60}")
        print(f"Dataset size: {len(t2_values)} samples")
        print(f"Device: {self.device}")
        
        # Initialize model
        model = T2ToSpectralRegressor(
            num_freq_points=spectral_functions.shape[1],
            hidden_dims=self.config.model.regressor_hidden_dims,
            dropout_rate=self.config.model.regressor_dropout,
            enforce_physics=self.config.model.enforce_physics
        ).to(self.device)
        
        # Prepare data
        dataset = self._prepare_regressor_dataset(t2_values, spectral_functions)
        train_size = int((1 - validation_split) * len(dataset))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.model.regressor_batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.model.regressor_batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Optimizer and scheduler
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.model.regressor_learning_rate
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=10, factor=0.5
        )
        
        # Training loop
        history = {
            'train_loss': [],
            'val_loss': [],
            'physics_loss': [],
            'learning_rate': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.model.regressor_epochs):
            # Training
            train_metrics = self._train_epoch_regressor(
                model, train_loader, optimizer, epoch
            )
            
            # Validation
            val_metrics = self._validate_regressor(model, val_loader)
            
            # Update history
            history['train_loss'].append(train_metrics['total'])
            history['val_loss'].append(val_metrics['total'])
            history['physics_loss'].append(train_metrics.get('physics', 0))
            history['learning_rate'].append(optimizer.param_groups[0]['lr'])
            
            # Learning rate scheduling
            scheduler.step(val_metrics['total'])
            
            # Early stopping check
            if val_metrics['total'] < best_val_loss:
                best_val_loss = val_metrics['total']
                patience_counter = 0
                
                if save_path:
                    self._save_model(model, save_path, 'regressor')
            else:
                patience_counter += 1
                
            if patience_counter >= 20:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
            
            # Progress report
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.config.model.regressor_epochs}: "
                      f"Train Loss = {train_metrics['total']:.6f}, "
                      f"Val Loss = {val_metrics['total']:.6f}, "
                      f"LR = {optimizer.param_groups[0]['lr']:.6f}")
        
        print(f"\n✓ Training completed. Best validation loss: {best_val_loss:.6f}")
        
        if plot_progress:
            self._plot_training_history(history, "T₂ → J(ω) Regressor")
        
        return history
    
    def train_vae(self,
                 spectral_functions: np.ndarray,
                 structures: np.ndarray,
                 validation_split: float = 0.2,
                 save_path: Optional[Path] = None,
                 plot_progress: bool = True) -> Dict:
        """
        Train Conditional VAE for J(ω) → Structure
        
        Args:
            spectral_functions: (N, num_frequencies) array of J(ω)
            structures: (N, structure_dim) array of flattened structures
            validation_split: Fraction for validation
            save_path: Where to save trained model
            plot_progress: Whether to plot training curves
            
        Returns:
            Training history dictionary
        """
        print(f"\n{'='*60}")
        print(f"Training Conditional VAE")
        print(f"{'='*60}")
        print(f"Dataset size: {len(spectral_functions)} samples")
        print(f"Device: {self.device}")
        
        # Initialize model
        model = ConditionalVAE(
            latent_dim=self.config.model.vae_latent_dim,
            condition_dim=spectral_functions.shape[1],
            hidden_dims=self.config.model.vae_hidden_dims,
            max_atoms=self.config.simulation.max_atoms,
            kl_weight=self.config.model.vae_kl_weight
        ).to(self.device)
        
        # Prepare data
        dataset = self._prepare_vae_dataset(spectral_functions, structures)
        train_size = int((1 - validation_split) * len(dataset))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.model.vae_batch_size,
            shuffle=True,
            num_workers=0
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.model.vae_batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Optimizer
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.config.model.vae_learning_rate
        )
        
        # Training loop
        history = {
            'train_loss': [],
            'val_loss': [],
            'recon_loss': [],
            'kl_loss': []
        }
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config.model.vae_epochs):
            # Training
            train_metrics = self._train_epoch_vae(
                model, train_loader, optimizer, epoch
            )
            
            # Validation
            val_metrics = self._validate_vae(model, val_loader)
            
            # Update history
            history['train_loss'].append(train_metrics['total'])
            history['val_loss'].append(val_metrics['total'])
            history['recon_loss'].append(train_metrics['recon'])
            history['kl_loss'].append(train_metrics['kl'])
            
            # Save best model
            if val_metrics['total'] < best_val_loss:
                best_val_loss = val_metrics['total']
                if save_path:
                    self._save_model(model, save_path, 'vae')
            
            # Progress report
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.config.model.vae_epochs}: "
                      f"Train Loss = {train_metrics['total']:.6f}, "
                      f"Val Loss = {val_metrics['total']:.6f} "
                      f"(Recon: {train_metrics['recon']:.4f}, KL: {train_metrics['kl']:.4f})")
        
        print(f"\n✓ Training completed. Best validation loss: {best_val_loss:.6f}")
        
        if plot_progress:
            self._plot_vae_history(history, "Conditional VAE")
        
        return history
    
    def _train_epoch_regressor(self, model: nn.Module, 
                              train_loader: DataLoader,
                              optimizer: optim.Optimizer,
                              epoch: int) -> Dict[str, float]:
        """Single training epoch for regressor"""
        model.train()
        total_loss = 0
        physics_loss = 0
        num_batches = 0
        
        for t2, j_omega_target in train_loader:
            t2 = t2.to(self.device)
            j_omega_target = j_omega_target.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output = model(t2)
            j_omega_pred = output['spectral_function']
            
            # Compute loss
            losses = model.compute_loss(output, j_omega_target, t2)
            loss = losses['total']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            physics_loss += losses.get('physics', 0)
            num_batches += 1
        
        return {
            'total': total_loss / num_batches,
            'physics': physics_loss / num_batches
        }
    
    def _validate_regressor(self, model: nn.Module, 
                           val_loader: DataLoader) -> Dict[str, float]:
        """Validation for regressor"""
        model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for t2, j_omega_target in val_loader:
                t2 = t2.to(self.device)
                j_omega_target = j_omega_target.to(self.device)
                
                output = model(t2)
                losses = model.compute_loss(output, j_omega_target, t2)
                
                total_loss += losses['total'].item()
                num_batches += 1
        
        return {'total': total_loss / num_batches}
    
    def _train_epoch_vae(self, model: nn.Module,
                        train_loader: DataLoader,
                        optimizer: optim.Optimizer,
                        epoch: int) -> Dict[str, float]:
        """Single training epoch for VAE"""
        model.train()
        total_loss = 0
        recon_loss = 0
        kl_loss = 0
        num_batches = 0
        
        for j_omega, structure_target in train_loader:
            j_omega = j_omega.to(self.device)
            structure_target = structure_target.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            output = model(structure_target, j_omega)
            
            # Loss
            losses = model.compute_loss(structure_target, j_omega, output)
            loss = losses['total']
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            recon_loss += losses['reconstruction'].item()
            kl_loss += losses['kl'].item()
            num_batches += 1
        
        return {
            'total': total_loss / num_batches,
            'recon': recon_loss / num_batches,
            'kl': kl_loss / num_batches
        }
    
    def _validate_vae(self, model: nn.Module,
                     val_loader: DataLoader) -> Dict[str, float]:
        """Validation for VAE"""
        model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for j_omega, structure_target in val_loader:
                j_omega = j_omega.to(self.device)
                structure_target = structure_target.to(self.device)
                
                output = model(structure_target, j_omega)
                losses = model.compute_loss(structure_target, j_omega, output)
                
                total_loss += losses['total'].item()
                num_batches += 1
        
        return {'total': total_loss / num_batches}
    
    def _prepare_regressor_dataset(self, t2_values: np.ndarray,
                                  spectral_functions: np.ndarray) -> TensorDataset:
        """Prepare dataset for regressor training"""
        # Convert to tensors
        t2_tensor = torch.FloatTensor(t2_values)
        spec_tensor = torch.FloatTensor(spectral_functions)
        
        # Ensure proper shapes
        if len(t2_tensor.shape) == 1:
            t2_tensor = t2_tensor.unsqueeze(1)
        
        return TensorDataset(t2_tensor, spec_tensor)
    
    def _prepare_vae_dataset(self, spectral_functions: np.ndarray,
                            structures: np.ndarray) -> TensorDataset:
        """Prepare dataset for VAE training"""
        spec_tensor = torch.FloatTensor(spectral_functions)
        struct_tensor = torch.FloatTensor(structures)
        
        return TensorDataset(spec_tensor, struct_tensor)
    
    def _save_model(self, model: nn.Module, path: Path, model_type: str):
        """Save model checkpoint"""
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'model_type': model_type,
            'config': self.config.model.__dict__
        }
        
        torch.save(checkpoint, path)
        print(f"✓ Model saved to {path}")
    
    def _plot_training_history(self, history: Dict, title: str):
        """Plot training curves"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train')
        plt.plot(history['val_loss'], label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{title} - Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if 'physics_loss' in history and any(history['physics_loss']):
            plt.subplot(1, 2, 2)
            plt.plot(history['physics_loss'], label='Physics Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Physics Loss')
            plt.title('Physics Constraint Loss')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_vae_history(self, history: Dict, title: str):
        """Plot VAE training curves"""
        plt.figure(figsize=(15, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(history['train_loss'], label='Train')
        plt.plot(history['val_loss'], label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Total Loss')
        plt.title(f'{title} - Total Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(history['recon_loss'])
        plt.xlabel('Epoch')
        plt.ylabel('Reconstruction Loss')
        plt.title('Reconstruction Loss')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 3)
        plt.plot(history['kl_loss'])
        plt.xlabel('Epoch')
        plt.ylabel('KL Loss')
        plt.title('KL Divergence')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()