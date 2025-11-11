"""
Database schema for DMA materials database
"""

from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, ForeignKey, JSON, Boolean
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import numpy as np

Base = declarative_base()


class Material(Base):
    """Material entity storing structural information"""
    __tablename__ = 'materials'
    
    id = Column(Integer, primary_key=True)
    formula = Column(String(100), nullable=False, index=True)
    space_group = Column(String(20))
    lattice_a = Column(Float)
    lattice_b = Column(Float)
    lattice_c = Column(Float)
    lattice_alpha = Column(Float)
    lattice_beta = Column(Float)
    lattice_gamma = Column(Float)
    volume = Column(Float)
    
    # Structure data as JSON
    structure_data = Column(JSON)  # Stores positions, species, etc.
    cif_data = Column(Text)  # CIF file content
    
    # Metadata
    source = Column(String(100))  # Where the material came from
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    
    # Relationships
    properties = relationship(
        "Property", 
        back_populates="material", 
        cascade="all, delete-orphan"
    )
    spectral_functions = relationship(
        "SpectralFunction", 
        back_populates="material", 
        cascade="all, delete-orphan"
    )
    validation_results = relationship(
        "ValidationResult", 
        back_populates="material", 
        cascade="all, delete-orphan"
    )
    
    def __repr__(self):
        return f"<Material(id={self.id}, formula='{self.formula}')>"
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'formula': self.formula,
            'space_group': self.space_group,
            'lattice': {
                'a': self.lattice_a,
                'b': self.lattice_b,
                'c': self.lattice_c,
                'alpha': self.lattice_alpha,
                'beta': self.lattice_beta,
                'gamma': self.lattice_gamma
            },
            'volume': self.volume,
            'structure_data': self.structure_data,
            'source': self.source,
            'created_at': (
                self.created_at.isoformat() if self.created_at else None
            )
        }


class Property(Base):
    """Material properties including T2 relaxation times"""
    __tablename__ = 'properties'
    
    id = Column(Integer, primary_key=True)
    material_id = Column(Integer, ForeignKey('materials.id'), nullable=False)
    
    # Relaxation times
    t2_experimental = Column(Float)  # Experimental T2 in microseconds
    t2_predicted = Column(Float)  # Predicted T2 in microseconds
    t2_uncertainty = Column(Float)  # Uncertainty in T2
    
    # Experimental conditions
    temperature = Column(Float)  # Kelvin
    magnetic_field = Column(Float)  # Tesla
    measurement_method = Column(String(50))
    
    # Other properties
    band_gap = Column(Float)  # eV
    magnetic_moment = Column(Float)  # Bohr magnetons
    
    # Disorder metrics
    positional_disorder = Column(Float)
    magnetic_disorder = Column(Float)
    isotopic_disorder = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=func.now())
    
    # Relationships
    material = relationship("Material", back_populates="properties")
    
    def __repr__(self):
        return (
            f"<Property(material_id={self.material_id}, "
            f"t2_exp={self.t2_experimental})>"
        )
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'material_id': self.material_id,
            't2_experimental': self.t2_experimental,
            't2_predicted': self.t2_predicted,
            't2_uncertainty': self.t2_uncertainty,
            'temperature': self.temperature,
            'magnetic_field': self.magnetic_field,
            'measurement_method': self.measurement_method,
            'band_gap': self.band_gap,
            'magnetic_moment': self.magnetic_moment,
            'disorder': {
                'positional': self.positional_disorder,
                'magnetic': self.magnetic_disorder,
                'isotopic': self.isotopic_disorder
            }
        }


class SpectralFunction(Base):
    """Spectral density functions J(ω)"""
    __tablename__ = 'spectral_functions'
    
    id = Column(Integer, primary_key=True)
    material_id = Column(Integer, ForeignKey('materials.id'), nullable=False)
    
    # Spectral function data
    frequencies = Column(JSON)  # Array of frequencies in THz
    spectral_density = Column(JSON)  # J(ω) values
    
    # Type and method
    function_type = Column(String(50))  # 'experimental', 'predicted', 'fitted'
    generation_method = Column(String(100))  # How it was generated
    
    # Parameters for analytical forms
    parameters = Column(JSON)  # e.g., {'alpha': 0.5, 'omega_c': 1.0} for Ohmic
    
    # Quality metrics
    sum_rule_error = Column(Float)
    causality_error = Column(Float)
    fit_quality = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=func.now())
    
    # Relationships
    material = relationship("Material", back_populates="spectral_functions")
    
    def __repr__(self):
        return (
            f"<SpectralFunction(material_id={self.material_id}, "
            f"type={self.function_type})>"
        )
    
    def get_arrays(self):
        """Get frequency and spectral density as numpy arrays"""
        freq = (
            np.array(self.frequencies) if self.frequencies else None
        )
        j_omega = (
            np.array(self.spectral_density) if self.spectral_density else None
        )
        return freq, j_omega
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'material_id': self.material_id,
            'function_type': self.function_type,
            'generation_method': self.generation_method,
            'parameters': self.parameters,
            'quality_metrics': {
                'sum_rule_error': self.sum_rule_error,
                'causality_error': self.causality_error,
                'fit_quality': self.fit_quality
            }
        }


class ValidationResult(Base):
    """Results from PME validation simulations"""
    __tablename__ = 'validation_results'
    
    id = Column(Integer, primary_key=True)
    material_id = Column(Integer, ForeignKey('materials.id'), nullable=False)
    
    # Simulation parameters
    simulation_method = Column(String(50))  # 'PME', 'CCE', etc.
    temperature = Column(Float)
    magnetic_field = Column(Float)
    
    # Results
    simulated_t2 = Column(Float)  # microseconds
    confidence_score = Column(Float)  # 0-1
    
    # Detailed metrics
    coherence_decay = Column(JSON)  # Time series data
    spectral_comparison = Column(JSON)  # Comparison metrics
    disorder_analysis = Column(JSON)  # Disorder contributions
    
    # Validation flags
    passed_sum_rules = Column(Boolean)
    passed_causality = Column(Boolean)
    passed_stability = Column(Boolean)
    
    # Metadata
    computation_time = Column(Float)  # seconds
    created_at = Column(DateTime, default=func.now())
    
    # Relationships
    material = relationship("Material", back_populates="validation_results")
    
    def __repr__(self):
        return (
            f"<ValidationResult(material_id={self.material_id}, "
            f"simulated_t2={self.simulated_t2})>"
        )
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'material_id': self.material_id,
            'simulation_method': self.simulation_method,
            'conditions': {
                'temperature': self.temperature,
                'magnetic_field': self.magnetic_field
            },
            'results': {
                'simulated_t2': self.simulated_t2,
                'confidence_score': self.confidence_score
            },
            'validation_flags': {
                'sum_rules': self.passed_sum_rules,
                'causality': self.passed_causality,
                'stability': self.passed_stability
            },
            'computation_time': self.computation_time
        }


class DesignRun(Base):
    """Track inverse design runs"""
    __tablename__ = 'design_runs'
    
    id = Column(Integer, primary_key=True)
    run_id = Column(String(100), unique=True, index=True)
    
    # Target specifications
    target_t2 = Column(Float)  # microseconds
    target_constraints = Column(JSON)  # Additional constraints
    
    # Results
    num_candidates = Column(Integer)
    best_material_id = Column(Integer, ForeignKey('materials.id'))
    success = Column(Boolean)
    
    # Performance metrics
    total_time = Column(Float)  # seconds
    num_iterations = Column(Integer)
    final_loss = Column(Float)
    
    # Configuration used
    config_snapshot = Column(JSON)
    
    # Metadata
    created_at = Column(DateTime, default=func.now())
    completed_at = Column(DateTime)
    
    def __repr__(self):
        return f"<DesignRun(run_id={self.run_id}, target_t2={self.target_t2})>"