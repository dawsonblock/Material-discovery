"""
Advanced validation and analysis tools
"""

import numpy as np
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from ..simulation.pme_simulator import PMESimulator
from ..database.materials_db import MaterialsDB


@dataclass
class ValidationReport:
    """Comprehensive validation report"""
    candidate_id: int
    pass_rate: float
    avg_confidence: float
    disorder_distribution: Dict
    failure_modes: Dict
    synthesis_feasibility: str
    recommendations: List[str]
    sensitivity_analysis: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'candidate_id': self.candidate_id,
            'pass_rate': self.pass_rate,
            'avg_confidence': self.avg_confidence,
            'disorder_distribution': self.disorder_distribution,
            'failure_modes': self.failure_modes,
            'synthesis_feasibility': self.synthesis_feasibility,
            'recommendations': self.recommendations,
            'sensitivity_analysis': self.sensitivity_analysis
        }


class AdvancedValidator:
    """
    Advanced validation beyond basic PME simulation
    
    This provides:
    - Cross-validation with database
    - Sensitivity analysis
    - Failure mode analysis
    - Synthesis feasibility assessment
    """
    
    def __init__(self, database: MaterialsDB, temperature: float = 4.0):
        """
        Initialize advanced validator
        
        Args:
            database: Materials database for cross-validation
            temperature: Operating temperature (K)
        """
        self.database = database
        self.simulator = PMESimulator(temperature=temperature)
        
    def comprehensive_validation(self,
                               candidate: Dict,
                               target_t2: float,
                               num_perturbations: int = 100) -> ValidationReport:
        """
        Perform comprehensive validation of design candidate
        
        Args:
            candidate: Candidate structure
            target_t2: Target T₂ (seconds)
            num_perturbations: Number of perturbations for sensitivity
            
        Returns:
            Detailed ValidationReport
        """
        print("\nPerforming comprehensive validation...")
        
        # Basic validation
        base_result = self.simulator.validate_design(candidate, target_t2)
        
        # Sensitivity analysis
        sensitivity = self.sensitivity_analysis(candidate, num_perturbations)
        
        # Cross-validation with database
        similar_materials = self._find_similar_materials(candidate)
        historical_performance = self._analyze_historical_performance(similar_materials)
        
        # Failure mode analysis
        failure_modes = self._analyze_failure_modes(candidate, base_result)
        
        # Synthesis feasibility
        synthesis_assessment = self._assess_synthesis_feasibility(candidate)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            base_result, sensitivity, historical_performance, synthesis_assessment
        )
        
        # Calculate overall metrics
        pass_rate = self._calculate_pass_rate(sensitivity)
        avg_confidence = np.mean([r.confidence_score for r in sensitivity['results']])
        
        # Disorder distribution
        disorder_dist = self._analyze_disorder_distribution(sensitivity)
        
        return ValidationReport(
            candidate_id=0,  # Would be set by database
            pass_rate=pass_rate,
            avg_confidence=avg_confidence,
            disorder_distribution=disorder_dist,
            failure_modes=failure_modes,
            synthesis_feasibility=synthesis_assessment['feasibility'],
            recommendations=recommendations,
            sensitivity_analysis=sensitivity
        )
    
    def sensitivity_analysis(self, 
                           candidate: Dict,
                           num_perturbations: int = 100) -> Dict:
        """
        Analyze sensitivity to synthesis variations
        
        This is critical for understanding robustness
        """
        print(f"  Running sensitivity analysis ({num_perturbations} perturbations)...")
        
        # Baseline
        baseline_result = self.simulator.validate_design(candidate, target_t2=100e-6)
        
        # Run perturbations
        results = []
        t2_values = []
        disorder_values = []
        
        for i in range(num_perturbations):
            # Add realistic perturbations
            perturbed = self._perturb_structure(
                candidate,
                perturbation_strength=0.05 * (1 + i / num_perturbations)  # Increasing strength
            )
            
            result = self.simulator.validate_design(perturbed, target_t2=100e-6)
            results.append(result)
            t2_values.append(result.predicted_t2)
            disorder_values.append(result.disorder_metrics.total_disorder)
        
        t2_array = np.array(t2_values)
        disorder_array = np.array(disorder_values)
        
        # Statistical analysis
        analysis = {
            'baseline_t2': baseline_result.predicted_t2,
            'mean_t2': np.mean(t2_array),
            'std_t2': np.std(t2_array),
            'cv_t2': np.std(t2_array) / np.mean(t2_array) if np.mean(t2_array) > 0 else np.inf,
            'worst_case': np.percentile(t2_array, 5),
            'best_case': np.percentile(t2_array, 95),
            'robust': np.std(t2_array) / np.mean(t2_array) < 0.2,
            'mean_disorder': np.mean(disorder_array),
            'std_disorder': np.std(disorder_array),
            'results': results
        }
        
        return analysis
    
    def _find_similar_materials(self, candidate: Dict, 
                               similarity_threshold: float = 0.7) -> List[Dict]:
        """Find similar materials in database"""
        # Get composition
        species = candidate.get('species', [])
        if not species:
            return []
        
        # Count elements
        element_counts: Dict[str, int] = {}
        for s in species:
            element_counts[s] = element_counts.get(s, 0) + 1
        
        # Query database for materials with similar composition
        all_materials = self.database.search_materials()
        similar = []
        
        for mat in all_materials:
            # Simple composition similarity
            mat_species = mat.structure_data.get('species', []) if mat.structure_data else []
            if not mat_species:
                continue
            
            # Check element overlap
            mat_elements = set(mat_species)
            cand_elements = set(species)
            
            overlap = len(mat_elements & cand_elements)
            union = len(mat_elements | cand_elements)
            
            if union > 0:
                similarity = overlap / union
                if similarity >= similarity_threshold:
                    similar.append(mat)
        
        return similar
    
    def _analyze_historical_performance(self, materials: List) -> Dict:
        """Analyze performance of similar materials"""
        if not materials:
            return {'status': 'novel', 'data': None}
        
        t2_values = []
        
        for mat in materials:
            # Get T₂ measurements
            properties = self.database.get_material_properties(mat.id, 't2_experimental')
            for prop in properties:
                if prop.value:
                    t2_values.append(prop.value * 1e-6)  # Convert to seconds
        
        if not t2_values:
            return {'status': 'no_data', 'data': None}
        
        return {
            'status': 'found',
            'data': {
                'num_materials': len(materials),
                'num_measurements': len(t2_values),
                'mean_t2': np.mean(t2_values),
                'std_t2': np.std(t2_values),
                'min_t2': np.min(t2_values),
                'max_t2': np.max(t2_values),
                'percentile_90': np.percentile(t2_values, 90)
            }
        }
    
    def _analyze_failure_modes(self, candidate: Dict, 
                              validation_result) -> Dict:
        """Identify dominant failure modes"""
        failure_modes = {}
        
        # Check disorder contributions
        disorder = validation_result.disorder_metrics
        if disorder.bond_variance > 0.3:
            failure_modes['bond_disorder'] = {
                'severity': 'high',
                'impact': 'Strong T₂ reduction from bond length variations'
            }
        
        if disorder.site_mixing > 0.2:
            failure_modes['site_mixing'] = {
                'severity': 'medium',
                'impact': 'Magnetic disorder from wrong-site occupancy'
            }
        
        # Check spectral validation
        if validation_result.spectral_validation:
            spec_val = validation_result.spectral_validation
            if not spec_val.get('causality', True):
                failure_modes['spectral_causality'] = {
                    'severity': 'high',
                    'impact': 'Unphysical spectral function'
                }
        
        # Temperature sensitivity
        if candidate.get('species'):
            heavy_elements = ['Gd', 'Dy', 'Er', 'Yb']
            if any(s in heavy_elements for s in candidate['species']):
                failure_modes['temperature_sensitivity'] = {
                    'severity': 'medium',
                    'impact': 'Strong temperature dependence expected'
                }
        
        return failure_modes
    
    def _assess_synthesis_feasibility(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """Assess synthesis feasibility"""
        challenges: List[str] = []
        suggested_routes: List[str] = []
        assessment: Dict[str, Any] = {
            'feasibility': 'UNKNOWN',
            'confidence': 0.5,
            'challenges': challenges,
            'suggested_routes': suggested_routes
        }
        
        species = candidate.get('species', [])
        if not species:
            return assessment
        
        # Check for air-sensitive elements
        air_sensitive = ['Li', 'Na', 'K', 'Ca', 'Sr', 'Ba']
        if any(s in air_sensitive for s in species):
            challenges.append('Air-sensitive elements require inert atmosphere')
            suggested_routes.append('Glovebox synthesis')
        
        # Check for high-temperature requirements
        refractory = ['W', 'Mo', 'Ta', 'Nb', 'Re']
        if any(s in refractory for s in species):
            challenges.append('High melting point elements')
            suggested_routes.append('Arc melting or high-T sintering')
        
        # Estimate overall feasibility
        num_challenges = len(challenges)
        if num_challenges == 0:
            assessment['feasibility'] = 'EASY'
            assessment['confidence'] = 0.9
        elif num_challenges == 1:
            assessment['feasibility'] = 'MODERATE'
            assessment['confidence'] = 0.7
        else:
            assessment['feasibility'] = 'DIFFICULT'
            assessment['confidence'] = 0.5
        
        return assessment
    
    def _generate_recommendations(self, base_result, sensitivity, 
                                 historical, synthesis) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Based on validation status
        if base_result.validation_status == "GO":
            recommendations.append("✓ Proceed with synthesis")
        elif base_result.validation_status == "CAUTION":
            recommendations.append("⚠ Consider additional optimization before synthesis")
        else:
            recommendations.append("✗ Do not synthesize - redesign needed")
        
        # Based on sensitivity
        if sensitivity['robust']:
            recommendations.append("✓ Design is robust to synthesis variations")
        else:
            recommendations.append("⚠ Tight synthesis control required (CV > 20%)")
        
        # Based on historical data
        if historical['status'] == 'novel':
            recommendations.append("ℹ Novel material class - no historical precedent")
        elif historical['status'] == 'found' and historical['data']:
            if base_result.predicted_t2 > 2 * historical['data']['max_t2']:
                recommendations.append("⚠ Prediction exceeds historical maximum by >2x")
        
        # Based on synthesis
        if synthesis['feasibility'] == 'DIFFICULT':
            recommendations.append("⚠ Challenging synthesis - consider simpler alternatives")
        
        for route in synthesis.get('suggested_routes', []):
            recommendations.append(f"→ Suggested synthesis: {route}")
        
        return recommendations
    
    def _calculate_pass_rate(self, sensitivity: Dict) -> float:
        """Calculate fraction of perturbations that pass validation"""
        if 'results' not in sensitivity:
            return 0.0
        
        passed = sum(1 for r in sensitivity['results'] 
                    if r.validation_status in ["GO", "CAUTION"])
        total = len(sensitivity['results'])
        
        return passed / total if total > 0 else 0.0
    
    def _analyze_disorder_distribution(self, sensitivity: Dict) -> Dict:
        """Analyze distribution of disorder scores"""
        if 'results' not in sensitivity:
            return {}
        
        disorder_scores = [r.disorder_metrics.total_disorder 
                          for r in sensitivity['results']]
        
        if not disorder_scores:
            return {}
        
        return {
            'low': sum(1 for d in disorder_scores if d < 0.1) / len(disorder_scores),
            'medium': sum(1 for d in disorder_scores if 0.1 <= d < 0.3) / len(disorder_scores),
            'high': sum(1 for d in disorder_scores if d >= 0.3) / len(disorder_scores),
            'mean': np.mean(disorder_scores),
            'std': np.std(disorder_scores)
        }
    
    def _perturb_structure(self, structure: Dict, 
                          perturbation_strength: float = 0.05) -> Dict:
        """
        Add realistic perturbations to structure
        Simulates synthesis variations
        """
        import copy
        perturbed = copy.deepcopy(structure)
        
        # Perturb positions
        if 'positions' in perturbed:
            positions = np.array(perturbed['positions'])
            noise = np.random.normal(0, perturbation_strength, positions.shape)
            positions += noise
            # Keep in unit cell
            positions = positions % 1.0
            perturbed['positions'] = positions.tolist()
        
        # Perturb lattice
        if 'lattice' in perturbed:
            lattice = np.array(perturbed['lattice'])
            lattice_noise = np.random.normal(0, perturbation_strength * 0.1, lattice.shape)
            lattice += lattice_noise
            perturbed['lattice'] = lattice.tolist()
        
        # Occasional defects
        if np.random.random() < 0.1:
            # Add vacancy
            if len(perturbed.get('positions', [])) > 1:
                idx = np.random.randint(len(perturbed['positions']))
                perturbed['positions'].pop(idx)
                if 'species' in perturbed and len(perturbed['species']) > idx:
                    perturbed['species'].pop(idx)
        
        # Site mixing
        if np.random.random() < 0.05 and 'species' in perturbed:
            species = perturbed['species']
            if len(species) > 1:
                i, j = np.random.choice(len(species), 2, replace=False)
                species[i], species[j] = species[j], species[i]
        
        return perturbed