"""
Complete inverse design pipeline
Orchestrates: Target → J(ω) → Structure → Validation
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm

from ..models.regressor import T2ToSpectralRegressor
from ..models.vae import ConditionalVAE
from ..simulation.pme_simulator import PMESimulator, PMEResult
from ..database.materials_db import MaterialsDB
from ..config import DMAConfig


@dataclass
class DesignCandidate:
    """Container for inverse-designed candidate"""
    structure: Dict
    predicted_t2: float
    target_t2: float
    J_omega: np.ndarray
    confidence_score: float
    validation_status: str
    disorder_score: float
    synthesis_difficulty: float = 0.0
    pme_result: Optional[PMEResult] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for storage"""
        return {
            'structure': self.structure,
            'predicted_t2': self.predicted_t2,
            'target_t2': self.target_t2,
            'J_omega': self.J_omega.tolist() if isinstance(self.J_omega, np.ndarray) else self.J_omega,
            'confidence_score': self.confidence_score,
            'validation_status': self.validation_status,
            'disorder_score': self.disorder_score,
            'synthesis_difficulty': self.synthesis_difficulty
        }


class InverseDesignPipeline:
    """
    End-to-end inverse design system
    
    This is the main orchestrator that:
    1. Takes user's target T₂
    2. Predicts optimal J(ω) using regressor
    3. Generates candidate structures using VAE
    4. Validates each with PME simulator
    5. Returns ranked, validated designs
    """
    
    def __init__(self,
                 regressor_path: Path,
                 vae_path: Path,
                 database: Optional[MaterialsDB] = None,
                 config: Optional[DMAConfig] = None):
        """
        Initialize inverse design pipeline
        
        Args:
            regressor_path: Path to trained regressor model
            vae_path: Path to trained VAE model
            database: Materials database instance
            config: DMA configuration
        """
        self.config = config or DMAConfig()
        self.device = self.config.get_device()
        self.database = database
        
        # Load models
        print("Loading models...")
        self.regressor = self._load_regressor(regressor_path)
        self.vae = self._load_vae(vae_path)
        
        # Initialize simulator
        self.simulator = PMESimulator(
            temperature=self.config.simulation.temperature,
            magnetic_field=self.config.simulation.magnetic_field,
            disorder_threshold=self.config.simulation.disorder_threshold,
            t2_tolerance=self.config.simulation.t2_tolerance
        )
        
        print(f"✓ Inverse design pipeline initialized on {self.device}")
    
    def design_material(
        self,
        target_t2: float,
        num_candidates: int = 50,
        constraints: Optional[Dict] = None,
        return_all: bool = False,
        save_results: bool = True
    ) -> List[DesignCandidate]:
        """
        Main inverse design function
        
        Args:
            target_t2: Target coherence time (seconds)
            num_candidates: Number of structures to generate
            constraints: Optional design constraints (e.g., elements, symmetry)
            return_all: If True, return all candidates; else only validated ones
            save_results: Whether to save results to database
            
        Returns:
            List of DesignCandidate objects, sorted by confidence
        """
        print(f"\n{'='*60}")
        print(f"INVERSE DESIGN: Target T₂ = {target_t2*1e6:.2f} μs")
        print(f"{'='*60}\n")
        
        # Step 1: Predict J(ω) from target T₂
        print("Step 1: Predicting optimal spectral function J(ω)...")
        J_omega, spectral_params = self._predict_spectral_function(target_t2)
        print(f"  ✓ Generated J(ω) with {len(J_omega)} frequency points")
        print(f"  ✓ Spectral parameters: {spectral_params}")
        
        # Step 2: Generate candidate structures
        print(f"\nStep 2: Generating {num_candidates} candidate structures...")
        structures = self._generate_structures(J_omega, num_candidates, constraints)
        print(f"  ✓ Generated {len(structures)} unique structures")
        
        # Step 3: Validate all candidates
        print(f"\nStep 3: Validating candidates with PME simulator...")
        candidates = []
        
        with tqdm(total=len(structures), desc="Validating") as pbar:
            for i, structure in enumerate(structures):
                # Run PME validation
                validation_result = self.simulator.validate_design(
                    structure=structure,
                    target_t2=target_t2,
                    J_omega=J_omega
                )
                
                # Estimate synthesis difficulty
                synthesis_difficulty = self._estimate_synthesis_difficulty(structure)
                
                # Create candidate
                candidate = DesignCandidate(
                    structure=structure,
                    predicted_t2=validation_result.predicted_t2,
                    target_t2=target_t2,
                    J_omega=J_omega,
                    confidence_score=validation_result.confidence_score,
                    validation_status=validation_result.validation_status,
                    disorder_score=validation_result.disorder_metrics.total_disorder,
                    synthesis_difficulty=synthesis_difficulty,
                    pme_result=validation_result
                )
                
                candidates.append(candidate)
                pbar.update(1)
        
        # Step 4: Filter and rank
        if not return_all:
            # Keep only GO and CAUTION candidates
            candidates = [c for c in candidates if c.validation_status in ["GO", "CAUTION"]]
        
        candidates = self._rank_candidates(candidates)
        
        # Summary statistics
        self._print_summary(candidates)
        
        # Save to database if requested
        if save_results and self.database and len(candidates) > 0:
            self._save_to_database(candidates[:10])  # Save top 10
        
        return candidates
    
    def _load_regressor(self, path: Path) -> T2ToSpectralRegressor:
        """Load trained regressor model"""
        if not path.exists():
            raise FileNotFoundError(f"Regressor model not found at {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        # Initialize model
        model = T2ToSpectralRegressor(
            num_freq_points=1000,  # Standard grid
            hidden_dims=self.config.model.regressor_hidden_dims,
            dropout_rate=self.config.model.regressor_dropout
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def _load_vae(self, path: Path) -> ConditionalVAE:
        """Load trained VAE model"""
        if not path.exists():
            raise FileNotFoundError(f"VAE model not found at {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        # Initialize model
        model = ConditionalVAE(
            latent_dim=self.config.model.vae_latent_dim,
            condition_dim=1000,  # Standard spectral grid
            hidden_dims=self.config.model.vae_hidden_dims,
            max_atoms=self.config.simulation.max_atoms
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def _predict_spectral_function(self, target_t2: float) -> Tuple[np.ndarray, Dict]:
        """Use regressor to predict J(ω) from T₂"""
        with torch.no_grad():
            t2_tensor = torch.tensor([[target_t2]], dtype=torch.float32).to(self.device)
            
            output = self.regressor(t2_tensor)
            J_omega = output['spectral_function'].cpu().numpy()[0]
            
            # Extract spectral parameters
            params = {
                'centers': output['centers'].cpu().numpy()[0],
                'widths': output['widths'].cpu().numpy()[0],
                'amplitudes': output['amplitudes'].cpu().numpy()[0]
            }
        
        return J_omega, params
    
    def _generate_structures(self, J_omega: np.ndarray,
                           num_samples: int,
                           constraints: Optional[Dict] = None) -> List[Dict]:
        """Use VAE to generate structures from J(ω)"""
        structures = []
        
        with torch.no_grad():
            J_omega_tensor = torch.tensor(J_omega, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            # Generate in batches for efficiency
            batch_size = 10
            num_batches = (num_samples + batch_size - 1) // batch_size
            
            for _ in range(num_batches):
                current_batch_size = min(batch_size, num_samples - len(structures))
                
                # Sample from VAE
                sampled_structures = self.vae.sample(
                    J_omega_tensor.repeat(current_batch_size, 1),
                    num_samples=1
                )
                
                # Convert to structure dictionaries
                for struct_output in sampled_structures:
                    structure = self._decode_structure(struct_output, constraints)
                    if structure is not None:
                        structures.append(structure)
                
                if len(structures) >= num_samples:
                    break
        
        return structures[:num_samples]
    
    def _decode_structure(self, vae_output: Dict, 
                         constraints: Optional[Dict] = None) -> Optional[Dict]:
        """
        Convert VAE output to structure dictionary
        
        Args:
            vae_output: Output from VAE containing positions, species, lattice
            constraints: Optional constraints to apply
            
        Returns:
            Structure dictionary or None if invalid
        """
        try:
            # Extract components
            positions = vae_output['positions'].cpu().numpy()
            species_logits = vae_output['species'].cpu().numpy()
            lattice = vae_output['lattice'].cpu().numpy()
            
            # Decode species from logits
            species_indices = np.argmax(species_logits, axis=-1)
            species = [self.config.simulation.allowed_elements[idx] for idx in species_indices]
            
            # Apply constraints if provided
            if constraints:
                if 'elements' in constraints:
                    # Filter to allowed elements
                    allowed = set(constraints['elements'])
                    if not all(s in allowed for s in species):
                        return None
                
                if 'min_atoms' in constraints:
                    if len(positions) < constraints['min_atoms']:
                        return None
            
            # Ensure valid structure
            if len(positions) == 0 or lattice.shape != (3, 3):
                return None
            
            # Create structure dictionary
            structure = {
                'positions': positions.tolist(),
                'species': species,
                'lattice': lattice.tolist(),
                'source': 'vae_generated'
            }
            
            return structure
            
        except Exception as e:
            print(f"Error decoding structure: {e}")
            return None
    
    def _estimate_synthesis_difficulty(self, structure: Dict) -> float:
        """
        Estimate synthesis difficulty on 0-10 scale
        
        Factors:
        - Number of different elements
        - Structural complexity
        - Known synthesis routes
        """
        species = structure.get('species', [])
        unique_species = len(set(species))
        
        # Base difficulty from composition
        if unique_species == 1:
            difficulty = 2.0  # Pure element
        elif unique_species == 2:
            difficulty = 4.0  # Binary
        elif unique_species == 3:
            difficulty = 6.0  # Ternary
        else:
            difficulty = 8.0  # Quaternary+
        
        # Adjust for specific elements
        difficult_elements = {'Tc', 'Pm', 'At', 'Fr', 'Ra', 'Ac'}
        if any(s in difficult_elements for s in species):
            difficulty += 2.0
        
        # Adjust for structure complexity
        num_atoms = len(structure.get('positions', []))
        if num_atoms > 20:
            difficulty += 1.0
        
        return np.clip(difficulty, 0, 10)
    
    def _rank_candidates(self, candidates: List[DesignCandidate]) -> List[DesignCandidate]:
        """
        Rank candidates by multi-objective optimization
        
        Objectives:
        1. T₂ accuracy (minimize error)
        2. High confidence score
        3. Low disorder
        4. Synthesis feasibility
        """
        def pareto_score(candidate: DesignCandidate) -> float:
            # T₂ accuracy (0-1, higher is better)
            t2_error = abs(candidate.predicted_t2 - candidate.target_t2) / candidate.target_t2
            t2_score = np.exp(-5 * t2_error)
            
            # Confidence (already 0-1)
            confidence = candidate.confidence_score
            
            # Disorder (0-1, lower is better)
            disorder_score = 1.0 - candidate.disorder_score
            
            # Synthesis (0-1, lower difficulty is better)
            synthesis_score = 1.0 - candidate.synthesis_difficulty / 10.0
            
            # Weighted combination
            weights = {
                't2': 0.4,
                'confidence': 0.3,
                'disorder': 0.2,
                'synthesis': 0.1
            }
            
            total_score = (
                weights['t2'] * t2_score +
                weights['confidence'] * confidence +
                weights['disorder'] * disorder_score +
                weights['synthesis'] * synthesis_score
            )
            
            return total_score
        
        # Sort by Pareto score
        candidates.sort(key=pareto_score, reverse=True)
        
        return candidates
    
    def _print_summary(self, candidates: List[DesignCandidate]):
        """Print summary of design results"""
        num_go = sum(1 for c in candidates if c.validation_status == "GO")
        num_caution = sum(1 for c in candidates if c.validation_status == "CAUTION")
        num_no_go = sum(1 for c in candidates if c.validation_status == "NO-GO")
        
        print(f"\n{'='*60}")
        print(f"VALIDATION SUMMARY:")
        print(f"  GO: {num_go} candidates")
        print(f"  CAUTION: {num_caution} candidates")
        print(f"  NO-GO: {num_no_go} candidates")
        print(f"{'='*60}")
        
        if num_go > 0:
            best = candidates[0]
            print(f"\nBEST CANDIDATE:")
            print(f"  Predicted T₂: {best.predicted_t2*1e6:.2f} μs")
            print(f"  Target T₂: {best.target_t2*1e6:.2f} μs")
            print(f"  Error: {abs(best.predicted_t2 - best.target_t2)/best.target_t2*100:.1f}%")
            print(f"  Confidence: {best.confidence_score:.2%}")
            print(f"  Disorder: {best.disorder_score:.3f}")
            print(f"  Synthesis difficulty: {best.synthesis_difficulty:.1f}/10")
            
            # Structure info
            structure = best.structure
            print(f"\n  Structure:")
            print(f"    Composition: {self._get_composition(structure)}")
            print(f"    Atoms: {len(structure.get('positions', []))}")
    
    def _get_composition(self, structure: Dict) -> str:
        """Get chemical formula from structure"""
        species = structure.get('species', [])
        if not species:
            return "Unknown"
        
        # Count elements
        counts = {}
        for s in species:
            counts[s] = counts.get(s, 0) + 1
        
        # Format as chemical formula
        formula = ""
        for element in sorted(counts.keys()):
            count = counts[element]
            if count == 1:
                formula += element
            else:
                formula += f"{element}{count}"
        
        return formula
    
    def _save_to_database(self, candidates: List[DesignCandidate]):
        """Save candidates to database"""
        if not self.database:
            return
        
        print(f"\nSaving top {len(candidates)} candidates to database...")
        
        for candidate in candidates:
            try:
                # Prepare data
                candidate_data = {
                    'target_t2': candidate.target_t2,
                    'predicted_t2': candidate.predicted_t2,
                    'spectral_function': candidate.J_omega.tolist(),
                    'structure': candidate.structure,
                    'confidence_score': candidate.confidence_score,
                    'validation_status': candidate.validation_status,
                    'disorder_score': candidate.disorder_score,
                    'synthesis_difficulty': candidate.synthesis_difficulty
                }
                
                # Add to database
                self.database.add_design_candidate(candidate_data)
                
            except Exception as e:
                print(f"Error saving candidate: {e}")
        
        print("✓ Candidates saved to database")