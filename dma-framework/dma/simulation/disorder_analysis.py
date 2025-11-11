"""
Structural disorder analysis for T₂ prediction
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.spatial.distance import cdist


@dataclass
class DisorderMetrics:
    """Container for disorder analysis results"""
    total_disorder: float
    bond_variance: float
    angle_variance: float
    site_mixing: float
    defect_density: float
    predicted_t2_degradation: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'total_disorder': self.total_disorder,
            'bond_variance': self.bond_variance,
            'angle_variance': self.angle_variance,
            'site_mixing': self.site_mixing,
            'defect_density': self.defect_density,
            'predicted_t2_degradation': self.predicted_t2_degradation
        }


class DisorderAnalyzer:
    """
    Analyzes structural disorder and predicts impact on T₂
    
    Key principle: Disorder → dephasing → reduced coherence time
    This is the first-line defense against bad designs.
    """
    
    def __init__(self, disorder_threshold: float = 0.15):
        """
        Initialize disorder analyzer
        
        Args:
            disorder_threshold: Maximum acceptable total disorder (0-1)
        """
        self.disorder_threshold = disorder_threshold
        
        # Empirical weights for different disorder types
        self.disorder_weights = {
            'bond': 0.4,      # Bond length variations
            'angle': 0.3,     # Bond angle variations
            'site': 0.2,      # Site mixing/antisites
            'defect': 0.1     # Vacancies and defects
        }
        
    def analyze_structure(self, structure: Dict) -> DisorderMetrics:
        """
        Comprehensive disorder analysis - the critical first filter
        
        Args:
            structure: Dict with keys:
                - 'positions': Atomic positions (fractional or Cartesian)
                - 'lattice': Lattice parameters (3x3 matrix)
                - 'species': Element types
                - 'expected_species': Expected species at each site (optional)
                - 'expected_sites': Expected number of sites (optional)
        
        Returns:
            DisorderMetrics object with all disorder components
        """
        # Extract structure data
        positions = np.array(structure.get('positions', []))
        lattice = np.array(structure.get('lattice', np.eye(3)))
        species = structure.get('species', [])
        
        if len(positions) == 0:
            return DisorderMetrics(
                total_disorder=1.0,
                bond_variance=1.0,
                angle_variance=1.0,
                site_mixing=1.0,
                defect_density=1.0,
                predicted_t2_degradation=0.99
            )
        
        # Calculate individual disorder metrics
        bond_var = self._calculate_bond_variance(positions, lattice, species)
        angle_var = self._calculate_angle_variance(positions, lattice)
        site_mix = self._calculate_site_mixing(structure)
        defect_dens = self._calculate_defect_density(structure)
        
        # Weighted total disorder
        total_disorder = (
            self.disorder_weights['bond'] * bond_var +
            self.disorder_weights['angle'] * angle_var +
            self.disorder_weights['site'] * site_mix +
            self.disorder_weights['defect'] * defect_dens
        )
        
        # Predict T₂ degradation using empirical model
        t2_degradation = self._predict_t2_degradation(total_disorder)
        
        return DisorderMetrics(
            total_disorder=total_disorder,
            bond_variance=bond_var,
            angle_variance=angle_var,
            site_mixing=site_mix,
            defect_density=defect_dens,
            predicted_t2_degradation=t2_degradation
        )
    
    def _calculate_bond_variance(self, positions: np.ndarray, 
                                lattice: np.ndarray, 
                                species: List[str]) -> float:
        """
        Calculate variance in bond lengths
        High variance indicates structural disorder
        """
        if len(positions) < 2:
            return 0.0
        
        # Convert fractional to Cartesian if needed
        if positions.max() <= 1.0:  # Likely fractional coordinates
            cart_positions = positions @ lattice
        else:
            cart_positions = positions
        
        # Calculate pairwise distances
        distances = cdist(cart_positions, cart_positions)
        
        # Find nearest neighbor distances (exclude self)
        bond_lengths = []
        for i in range(len(positions)):
            # Get distances to other atoms
            dists = distances[i, :]
            dists = dists[dists > 0.1]  # Exclude self
            
            # Find nearest neighbors (within typical bond range)
            nn_mask = (dists > 0.5) & (dists < 4.0)  # Angstroms
            if np.any(nn_mask):
                nn_dists = dists[nn_mask]
                bond_lengths.extend(nn_dists)
        
        if len(bond_lengths) < 2:
            return 0.0
        
        # Calculate normalized variance
        bond_array = np.array(bond_lengths)
        mean_bond = np.mean(bond_array)
        std_bond = np.std(bond_array)
        
        # Normalize by mean (coefficient of variation)
        variance = std_bond / mean_bond if mean_bond > 0 else 0.0
        
        # Account for different bond types
        if len(set(species)) > 1:
            # Multiple species - expect more variation
            variance *= 0.7  # Reduce penalty
        
        return np.clip(variance, 0.0, 1.0)
    
    def _calculate_angle_variance(self, positions: np.ndarray, 
                                 lattice: np.ndarray) -> float:
        """
        Calculate variance in bond angles
        Deviations from ideal angles indicate disorder
        """
        if len(positions) < 3:
            return 0.0
        
        # Convert to Cartesian
        if positions.max() <= 1.0:
            cart_positions = positions @ lattice
        else:
            cart_positions = positions
        
        angles = []
        num_atoms = len(positions)
        
        # Find triplets for angle calculation
        for i in range(num_atoms):
            neighbors = self._find_neighbors(i, cart_positions, max_dist=4.0)
            
            if len(neighbors) < 2:
                continue
            
            # Calculate angles between neighbor pairs
            for j in range(len(neighbors)):
                for k in range(j+1, len(neighbors)):
                    angle = self._calculate_angle(
                        cart_positions[i],
                        cart_positions[neighbors[j]],
                        cart_positions[neighbors[k]]
                    )
                    angles.append(angle)
        
        if len(angles) < 2:
            return 0.0
        
        # Common ideal angles in crystals
        ideal_angles = [60, 90, 109.47, 120, 180]  # degrees
        
        # Find deviation from nearest ideal angle
        deviations = []
        for angle in angles:
            min_deviation = min(abs(angle - ideal) for ideal in ideal_angles)
            deviations.append(min_deviation)
        
        # Normalize by maximum possible deviation (90°)
        avg_deviation = np.mean(deviations)
        variance = avg_deviation / 90.0
        
        return np.clip(variance, 0.0, 1.0)
    
    def _calculate_site_mixing(self, structure: Dict) -> float:
        """
        Calculate degree of site mixing (antisites, wrong occupancy)
        Critical for magnetic materials where site order matters
        """
        species = structure.get('species', [])
        expected_species = structure.get('expected_species', species)
        
        if len(species) == 0 or len(expected_species) == 0:
            return 0.0
        
        # Ensure same length
        min_len = min(len(species), len(expected_species))
        species = species[:min_len]
        expected_species = expected_species[:min_len]
        
        # Count mismatches
        mismatches = sum(1 for s, e in zip(species, expected_species) if s != e)
        mixing_fraction = mismatches / len(species)
        
        # Additional check for concentration variations
        if len(set(species)) > 1:
            # Check if element ratios match expected
            for element in set(expected_species):
                expected_count = expected_species.count(element)
                actual_count = species.count(element)
                if expected_count > 0:
                    ratio_error = abs(actual_count - expected_count) / expected_count
                    mixing_fraction = max(mixing_fraction, ratio_error * 0.5)
        
        return np.clip(mixing_fraction, 0.0, 1.0)
    
    def _calculate_defect_density(self, structure: Dict) -> float:
        """
        Estimate defect density (vacancies, interstitials)
        """
        positions = structure.get('positions', [])
        expected_sites = structure.get('expected_sites', len(positions))
        
        if expected_sites == 0:
            return 0.0
        
        # Vacancy fraction
        actual_sites = len(positions)
        vacancy_fraction = 1.0 - (actual_sites / expected_sites)
        vacancy_fraction = max(0.0, vacancy_fraction)
        
        # Check for suspiciously close atoms (interstitials)
        if len(positions) > 1:
            positions_array = np.array(positions)
            lattice = structure.get('lattice', np.eye(3))
            
            if positions_array.max() <= 1.0:
                cart_positions = positions_array @ lattice
            else:
                cart_positions = positions_array
            
            distances = cdist(cart_positions, cart_positions)
            np.fill_diagonal(distances, np.inf)
            
            # Count too-close pairs (likely interstitials)
            min_allowed_dist = 0.5  # Angstroms
            too_close = np.sum(distances < min_allowed_dist) / 2  # Each pair counted twice
            interstitial_fraction = too_close / len(positions)
        else:
            interstitial_fraction = 0.0
        
        # Total defect density
        defect_density = vacancy_fraction + interstitial_fraction
        
        return np.clip(defect_density, 0.0, 1.0)
    
    def _predict_t2_degradation(self, total_disorder: float) -> float:
        """
        Empirical model: disorder → T₂ degradation
        
        Based on: T₂(disorder) = T₂(perfect) * exp(-α * disorder²)
        
        This is the KEY HEURISTIC that filters out bad designs early
        """
        # Empirical parameters from materials database
        alpha = 5.0  # Sensitivity parameter
        beta = 2.0   # Nonlinearity parameter
        
        # Degradation model
        degradation = 1.0 - np.exp(-alpha * total_disorder**beta)
        
        # Additional penalty for very high disorder
        if total_disorder > 0.3:
            degradation = min(0.95, degradation * 1.5)
        
        return np.clip(degradation, 0.0, 0.99)
    
    def _find_neighbors(self, atom_idx: int, positions: np.ndarray, 
                       max_dist: float) -> List[int]:
        """Find neighboring atoms within max_dist"""
        ref_pos = positions[atom_idx]
        distances = np.linalg.norm(positions - ref_pos, axis=1)
        
        # Exclude self and find within range
        neighbor_mask = (distances > 0.1) & (distances < max_dist)
        neighbors = np.where(neighbor_mask)[0]
        
        return neighbors.tolist()
    
    def _calculate_angle(self, center: np.ndarray, pos1: np.ndarray, 
                        pos2: np.ndarray) -> float:
        """Calculate angle between three atoms (in degrees)"""
        # Vectors from center to neighbors
        v1 = pos1 - center
        v2 = pos2 - center
        
        # Normalize
        v1_norm = v1 / (np.linalg.norm(v1) + 1e-10)
        v2_norm = v2 / (np.linalg.norm(v2) + 1e-10)
        
        # Calculate angle
        cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
        angle = np.arccos(cos_angle) * 180 / np.pi
        
        return angle
    
    def is_acceptable(self, disorder_metrics: DisorderMetrics) -> bool:
        """
        Go/No-Go decision based on disorder
        This is the critical threshold that prevents bad designs
        """
        return disorder_metrics.total_disorder <= self.disorder_threshold
    
    def get_disorder_report(self, disorder_metrics: DisorderMetrics) -> str:
        """Generate human-readable disorder report"""
        report: List[str] = []
        report.append(f"Total Disorder Score: {disorder_metrics.total_disorder:.3f}")
        report.append(f"  - Bond variance: {disorder_metrics.bond_variance:.3f}")
        report.append(f"  - Angle variance: {disorder_metrics.angle_variance:.3f}")
        report.append(f"  - Site mixing: {disorder_metrics.site_mixing:.3f}")
        report.append(f"  - Defect density: {disorder_metrics.defect_density:.3f}")
        report.append(f"Predicted T₂ degradation: {disorder_metrics.predicted_t2_degradation*100:.1f}%")
        
        if disorder_metrics.total_disorder > self.disorder_threshold:
            report.append(f"⚠️  EXCEEDS THRESHOLD ({self.disorder_threshold})")
        
        return "\n".join(report)