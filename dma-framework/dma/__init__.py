"""
Dynamic Materials Architecture (DMA) Framework

Inverse Design System for Quantum Materials
"""



from .config import DMAConfig
from .database import MaterialsDB
from .models import T2ToSpectralRegressor, ConditionalVAE
from .simulation import PMESimulator
from .inverse_design import InverseDesignPipeline

__version__ = "1.0.0"
__author__ = "DMA Team"
__license__ = "MIT"

__all__ = [
    "DMAConfig",
    "MaterialsDB", 
    "T2ToSpectralRegressor",
    "ConditionalVAE",
    "PMESimulator",
    "InverseDesignPipeline"
]