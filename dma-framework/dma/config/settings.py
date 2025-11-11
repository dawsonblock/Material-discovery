"""
Global configuration for DMA Framework
"""

import os
from dataclasses import dataclass, field
from typing import Optional
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Neural network model configurations"""
    # Regressor settings
    regressor_hidden_dims: list = field(default_factory=lambda: [512, 1024, 2048, 1024, 512])
    regressor_dropout: float = 0.2
    regressor_learning_rate: float = 1e-4
    regressor_batch_size: int = 32
    regressor_epochs: int = 200
    
    # VAE settings
    vae_latent_dim: int = 128
    vae_hidden_dims: list = field(default_factory=lambda: [256, 512, 1024])
    vae_learning_rate: float = 1e-4
    vae_batch_size: int = 16
    vae_epochs: int = 300
    vae_kl_weight: float = 0.1
    
    # Physics constraints
    enforce_sum_rules: bool = True
    enforce_positivity: bool = True
    enforce_causality: bool = True
    physics_loss_weight: float = 0.1


@dataclass
class SimulationConfig:
    """PME simulation settings"""
    max_atoms: int = 100
    cutoff_radius: float = 10.0  # Angstroms
    temperature: float = 300.0  # Kelvin
    magnetic_field: float = 1.0  # Tesla
    time_steps: int = 10000
    dt: float = 0.1  # ps
    
    # Disorder analysis
    disorder_types: list = field(default_factory=lambda: ["positional", "magnetic", "isotopic"])
    disorder_threshold: float = 0.1
    correlation_cutoff: float = 5.0  # Angstroms


@dataclass
class DatabaseConfig:
    """Database configuration"""
    db_url: str = "sqlite:///dma_materials.db"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10
    
    # Caching
    enable_cache: bool = True
    cache_size: int = 1000
    cache_ttl: int = 3600  # seconds


@dataclass
class InverseDesignConfig:
    """Inverse design pipeline settings"""
    num_candidates: int = 10
    optimization_steps: int = 100
    temperature_annealing: bool = True
    initial_temperature: float = 1.0
    final_temperature: float = 0.01
    
    # Validation thresholds
    t2_tolerance: float = 0.1  # 10% tolerance
    structure_similarity_threshold: float = 0.9
    validation_confidence_threshold: float = 0.8
    
    # Search strategies
    use_evolutionary_search: bool = True
    population_size: int = 50
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7


class DMAConfig:
    """Main configuration class for DMA Framework"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.model = ModelConfig()
        self.simulation = SimulationConfig()
        self.database = DatabaseConfig()
        self.inverse_design = InverseDesignConfig()
        
        # Paths
        self.base_path = Path(__file__).parent.parent.parent
        self.data_path = self.base_path / "data"
        self.models_path = self.base_path / "models"
        self.results_path = self.base_path / "results"
        self.logs_path = self.base_path / "logs"
        
        # Create directories
        for path in [self.data_path, self.models_path, self.results_path, self.logs_path]:
            path.mkdir(exist_ok=True, parents=True)
        
        # Load from file if provided
        if config_path:
            self.load_from_file(config_path)
        
        # Override with environment variables
        self._load_from_env()
    
    def load_from_file(self, config_path: str):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                setattr(self.model, key, value)
        
        if 'simulation' in config_dict:
            for key, value in config_dict['simulation'].items():
                setattr(self.simulation, key, value)
        
        if 'database' in config_dict:
            for key, value in config_dict['database'].items():
                setattr(self.database, key, value)
        
        if 'inverse_design' in config_dict:
            for key, value in config_dict['inverse_design'].items():
                setattr(self.inverse_design, key, value)
    
    def _load_from_env(self):
        """Override settings with environment variables"""
        # Database URL from environment
        if 'DMA_DATABASE_URL' in os.environ:
            self.database.db_url = os.environ['DMA_DATABASE_URL']
        
        # Model paths
        if 'DMA_MODELS_PATH' in os.environ:
            self.models_path = Path(os.environ['DMA_MODELS_PATH'])
        
        if 'DMA_DATA_PATH' in os.environ:
            self.data_path = Path(os.environ['DMA_DATA_PATH'])
    
    def save_to_file(self, config_path: str):
        """Save current configuration to YAML file"""
        config_dict = {
            'model': self.model.__dict__,
            'simulation': self.simulation.__dict__,
            'database': self.database.__dict__,
            'inverse_design': self.inverse_design.__dict__,
            'paths': {
                'data': str(self.data_path),
                'models': str(self.models_path),
                'results': str(self.results_path),
                'logs': str(self.logs_path)
            }
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def get_device(self):
        """Get PyTorch device"""
        import torch
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def __repr__(self):
        return f"DMAConfig(base_path={self.base_path})"