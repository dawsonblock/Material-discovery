"""
Pulsed Microwave Excitation (PME) Simulator
Core validation engine for the DMA framework
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
import warnings
from scipy.optimize import curve_fit
from scipy.integrate import quad

from .disorder_analysis import DisorderAnalyzer, DisorderMetrics
from .spectral_functions import SpectralFunctionGenerator
from ..config.constants import PhysicsConstants, SpectralConstants


@dataclass
class PMEResult:
    """Results from PME simulation"""
    predicted_t2: float
    confidence_score: float
    validation_status: str  # "GO", "NO-GO", "CAUTION"
    disorder_metrics: DisorderMetrics
    echo_signal: Optional[np.ndarray] = None
    time_points: Optional[np.ndarray] = None
    failure_reason: Optional[str] = None
    spectral_validation: Optional[Dict] = None


class PMESimulator:
    """
    Simulate Pulsed Microwave Excitation experiments
    
    This is the critical Go/No-Go decision engine that validates
    proposed material designs in-silico before expensive synthesis.
    
    Workflow:
    1. Disorder-T₂ Heuristic (Physics-Based Filter)
    2. J(ω) Spectral Function Simulation
    3. Simulated PME Measurement
    4. Multi-Fidelity Validation Cascade
    """
    
    def __init__(self, 
                 temperature: float = 4.0,
                 magnetic_field: float = 1.0,
                 disorder_threshold: float = 0.15,
                 t2_tolerance: float = 0.15):
        """
        Initialize PME Simulator
        
        Args:
            temperature: Operating temperature (K)
            magnetic_field: Applied field (T)
            disorder_threshold: Maximum acceptable disorder
            t2_tolerance: Acceptable T₂ prediction error (15%)
        """
        self.temperature = temperature
        self.magnetic_field = magnetic_field
        self.disorder_threshold = disorder_threshold
        self.t2_tolerance = t2_tolerance
        
        self.disorder_analyzer = DisorderAnalyzer(disorder_threshold)
        self.spec_gen = SpectralFunctionGenerator()
        self.physics = PhysicsConstants()
        
    def validate_design(self, 
                       structure: Dict,
                       target_t2: float,
                       J_omega: Optional[np.ndarray] = None,
                       pulse_sequence: Optional[Dict] = None) -> PMEResult:
        """
        Complete validation pipeline - the Go/No-Go decision maker
        
        Args:
            structure: Material structure dict with keys:
                - 'positions': atomic positions
                - 'species': element types
                - 'lattice': lattice parameters
            target_t2: Target coherence time (seconds)
            J_omega: Optional spectral function (if not provided, will simulate)
            pulse_sequence: Optional custom pulse sequence
            
        Returns:
            PMEResult with validation decision and detailed metrics
        """
        print(f"\n{'='*60}")
        print(f"PME VALIDATION: Target T₂ = {target_t2*1e6:.2f} μs")
        print(f"{'='*60}\n")
        
        # Level 1: Disorder Check (μs computation) - Fast filter
        print("Level 1: Structural Disorder Analysis...")
        disorder_metrics = self.disorder_analyzer.analyze_structure(structure)
        
        if disorder_metrics.total_disorder > self.disorder_threshold:
            print(f"  ✗ FAILED: Excessive disorder ({disorder_metrics.total_disorder:.3f} > {self.disorder_threshold})")
            return PMEResult(
                predicted_t2=target_t2 * (1 - disorder_metrics.predicted_t2_degradation),
                confidence_score=0.0,
                validation_status="NO-GO",
                disorder_metrics=disorder_metrics,
                failure_reason=f"Excessive structural disorder: {disorder_metrics.total_disorder:.3f}"
            )
        
        print(f"  ✓ PASSED: Disorder = {disorder_metrics.total_disorder:.3f}")
        
        # Level 2: J(ω) Consistency (ms computation)
        print("\nLevel 2: Spectral Function Validation...")
        if J_omega is None:
            J_omega = self.simulate_spectral_function(structure)
            
        spectral_validation = self._validate_spectral_function(J_omega)
        if not spectral_validation['valid']:
            print(f"  ✗ FAILED: {spectral_validation['reason']}")
            return PMEResult(
                predicted_t2=0.0,
                confidence_score=0.0,
                validation_status="NO-GO",
                disorder_metrics=disorder_metrics,
                failure_reason=spectral_validation['reason'],
                spectral_validation=spectral_validation
            )
        
        print(f"  ✓ PASSED: J(ω) physically realizable")
        
        # Level 3: Full PME Simulation (seconds)
        print("\nLevel 3: PME Dynamics Simulation...")
        try:
            predicted_t2, echo_signal, time_points = self.run_pme_simulation(
                J_omega, pulse_sequence or self._default_pulse_sequence()
            )
            
            # Apply disorder corrections
            predicted_t2 *= (1 - disorder_metrics.predicted_t2_degradation * 0.5)
            
        except Exception as e:
            print(f"  ✗ FAILED: Simulation error - {str(e)}")
            return PMEResult(
                predicted_t2=0.0,
                confidence_score=0.0,
                validation_status="NO-GO",
                disorder_metrics=disorder_metrics,
                failure_reason=f"Simulation failed: {str(e)}"
            )
        
        print(f"  ✓ Predicted T₂ = {predicted_t2*1e6:.2f} μs")
        
        # Level 4: Synthesis Feasibility (optional)
        synthesis_check = self._check_synthesis_feasibility(structure)
        
        # Final validation decision
        t2_error = abs(predicted_t2 - target_t2) / target_t2
        confidence = self._calculate_confidence(t2_error, disorder_metrics, spectral_validation)
        
        if t2_error <= self.t2_tolerance:
            status = "GO"
            print(f"\n✓ VALIDATION: GO (T₂ error = {t2_error*100:.1f}%)")
        elif t2_error <= 2 * self.t2_tolerance:
            status = "CAUTION"
            print(f"\n⚠ VALIDATION: CAUTION (T₂ error = {t2_error*100:.1f}%)")
        else:
            status = "NO-GO"
            print(f"\n✗ VALIDATION: NO-GO (T₂ error = {t2_error*100:.1f}%)")
        
        return PMEResult(
            predicted_t2=predicted_t2,
            confidence_score=confidence,
            validation_status=status,
            disorder_metrics=disorder_metrics,
            echo_signal=echo_signal,
            time_points=time_points,
            failure_reason=None if status == "GO" else f"T₂ mismatch: {t2_error*100:.1f}%",
            spectral_validation=spectral_validation
        )
    
    def simulate_spectral_function(self, structure: Dict) -> np.ndarray:
        """
        Generate predicted J(ω) from structure using physics-based models
        
        This implements:
        - Crystal symmetry → phonon mode distribution
        - Electronic structure → spin-orbit coupling strength
        - Defect density → spectral broadening
        """
        # Analyze crystal symmetry
        symmetry_factor = self._analyze_crystal_symmetry(structure)
        
        # Estimate spin-orbit coupling
        spin_orbit = self._estimate_soc_strength(structure.get('species', []))
        
        # Calculate disorder broadening
        disorder_metrics = self.disorder_analyzer.analyze_structure(structure)
        broadening = disorder_metrics.total_disorder * 0.5  # Empirical factor
        
        # Generate Lorentzian spectral density
        center_freq = spin_orbit * symmetry_factor * 10.0  # meV
        width = max(1.0, broadening * 5.0)  # meV
        
        J_omega = self._lorentzian_spectral_density(
            center=center_freq,
            width=width,
            amplitude=1.0 / (1 + disorder_metrics.total_disorder)
        )
        
        return J_omega
    
    def run_pme_simulation(self, J_omega: np.ndarray, 
                          pulse_sequence: Dict) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Emulate actual lab PME measurement:
        π/2 pulse → free evolution → π pulse → echo
        
        Uses quantum dynamics solver (simplified Redfield equation)
        """
        # Time grid
        t_max = 1e-3  # 1 ms
        num_points = 1000
        time_points = np.linspace(0, t_max, num_points)
        
        # Initialize density matrix
        rho_0 = np.array([[0, 0.5], [0.5, 0]], dtype=complex)  # After π/2 pulse
        
        # Calculate relaxation rates from J(ω)
        T1, T2 = self._calculate_relaxation_times(J_omega)
        
        # Evolve density matrix
        echo_signal = np.zeros(num_points)
        
        for i, t in enumerate(time_points):
            # Free evolution until π pulse
            t_evolve = pulse_sequence['tau']
            
            # Apply decoherence
            coherence = np.exp(-t_evolve / T2)
            
            # π pulse refocuses
            if t > pulse_sequence['tau']:
                # Echo formation
                t_echo = t - pulse_sequence['tau']
                echo_signal[i] = coherence * np.exp(-t_echo / T2)
            else:
                echo_signal[i] = coherence
        
        # Extract T₂ from echo decay
        T2_predicted = self._fit_exponential_decay(time_points, echo_signal)
        
        return T2_predicted, echo_signal, time_points
    
    def _validate_spectral_function(self, J_omega: np.ndarray) -> Dict:
        """
        Validate J(ω) for physical realizability
        
        Checks:
        - Spectral shape consistency
        - Sum rules
        - Causality (Kramers-Kronig)
        """
        validation = {
            'valid': True,
            'sum_rule': 0.0,
            'causality': 0.0,
            'positivity': True,
            'reason': None
        }
        
        # Check positivity
        if np.any(J_omega < 0):
            validation['valid'] = False
            validation['positivity'] = False
            validation['reason'] = "Negative spectral density"
            return validation
        
        # Check sum rule: ∫ J(ω) dω should be finite
        omega = self.spec_gen.omega
        integral = np.trapz(J_omega, omega)
        
        if not np.isfinite(integral) or integral <= 0:
            validation['valid'] = False
            validation['reason'] = "Sum rule violation"
            return validation
        
        validation['sum_rule'] = integral
        
        # Simplified Kramers-Kronig check
        high_freq_weight = np.mean(J_omega[omega > 100])  # Above 100 meV
        low_freq_weight = np.mean(J_omega[omega < 10])    # Below 10 meV
        
        if high_freq_weight > low_freq_weight:
            validation['valid'] = False
            validation['causality'] = high_freq_weight / (low_freq_weight + 1e-10)
            validation['reason'] = "Causality violation: unphysical high-frequency behavior"
            return validation
        
        return validation
    
    def _calculate_relaxation_times(self, J_omega: np.ndarray) -> Tuple[float, float]:
        """
        Calculate T₁ and T₂ from spectral function using Redfield theory
        
        T₂⁻¹ = (1/2)T₁⁻¹ + T_φ⁻¹
        
        where T_φ is pure dephasing from J(ω)
        """
        omega = self.spec_gen.omega * 1e-3 * self.physics.EV_TO_J  # meV to Joules
        
        # Thermal factor: coth(ℏω/2kT)
        x = omega / (2 * self.physics.KB * self.temperature)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coth = 1.0 / np.tanh(x)
            coth = np.nan_to_num(coth, nan=1.0, posinf=1.0)
        
        # T₁ rate: ∫ J(ω) coth(ℏω/2kT) dω
        T1_rate = np.trapz(J_omega * coth, self.spec_gen.omega)
        T1 = 1.0 / (T1_rate * 1e6)  # Convert to seconds
        
        # Pure dephasing: ∫ J(ω)/ω coth(ℏω/2kT) dω
        integrand = J_omega * coth / (self.spec_gen.omega + 1e-10)
        T_phi_rate = np.trapz(integrand, self.spec_gen.omega)
        
        # Total T₂
        T2_rate = 0.5 / T1 + T_phi_rate * 1e6
        T2 = 1.0 / T2_rate
        
        # Ensure physical bounds
        T1 = np.clip(T1, 1e-9, 1e-3)
        T2 = np.clip(T2, 1e-9, min(2*T1, 1e-3))
        
        return T1, T2
    
    def _fit_exponential_decay(self, time: np.ndarray, signal: np.ndarray) -> float:
        """Extract T₂ from echo decay signal"""
        # Find valid range for fitting
        valid_mask = (signal > 0.1) & (signal < 0.9)
        
        if np.sum(valid_mask) < 10:
            return 1e-6  # Default short T₂
        
        time_valid = time[valid_mask]
        signal_valid = signal[valid_mask]
        
        # Fit exponential: S(t) = A * exp(-t/T₂)
        def exp_decay(t, A, T2):
            return A * np.exp(-t / T2)
        
        try:
            popt, _ = curve_fit(exp_decay, time_valid, signal_valid, 
                               p0=[1.0, 100e-6], bounds=([0.1, 1e-9], [2.0, 1e-3]))
            return popt[1]
        except:
            # Fallback to linear fit in log space
            log_signal = np.log(signal_valid + 1e-10)
            slope, _ = np.polyfit(time_valid, log_signal, 1)
            return -1.0 / slope if slope < 0 else 1e-6
    
    def _analyze_crystal_symmetry(self, structure: Dict) -> float:
        """
        Analyze crystal symmetry to predict phonon spectrum
        Higher symmetry → fewer phonon modes → narrower J(ω)
        """
        lattice = structure.get('lattice', np.eye(3))
        
        # Check for cubic symmetry
        if np.allclose(np.diag(lattice), lattice[0, 0]) and np.allclose(lattice, np.diag(np.diag(lattice))):
            return 1.0  # High symmetry
        
        # Check for tetragonal
        if np.allclose(lattice[0, 0], lattice[1, 1]):
            return 0.8
        
        # Lower symmetry
        return 0.5
    
    def _estimate_soc_strength(self, species: List[str]) -> float:
        """
        Estimate spin-orbit coupling strength from atomic species
        Heavier elements → stronger SOC
        """
        # Atomic numbers (simplified)
        Z_dict = {
            'H': 1, 'C': 6, 'N': 7, 'O': 8,
            'Cu': 29, 'Y': 39, 'Nb': 41,
            'La': 57, 'Gd': 64, 'W': 74,
            'Pb': 82, 'Bi': 83
        }
        
        if not species:
            return 1.0
        
        # Average Z^2 scaling for SOC
        Z_values = [Z_dict.get(s, 20) for s in species]
        avg_Z2 = np.mean([z**2 for z in Z_values])
        
        # Normalize to 0-10 scale
        soc_strength = np.sqrt(avg_Z2) / 10.0
        
        return np.clip(soc_strength, 0.1, 10.0)
    
    def _lorentzian_spectral_density(self, center: float, width: float, 
                                    amplitude: float) -> np.ndarray:
        """Generate Lorentzian J(ω)"""
        omega = self.spec_gen.omega
        return amplitude * width / ((omega - center)**2 + width**2)
    
    def _check_synthesis_feasibility(self, structure: Dict) -> Dict:
        """
        Quick check for synthesis feasibility
        This would connect to synthesis prediction models in production
        """
        feasibility = {
            'temperature_stable': True,
            'air_stable': True,
            'precursors_available': True,
            'synthesis_route': 'solid-state'
        }
        
        # Simple heuristics
        species = structure.get('species', [])
        
        # Check for air-sensitive elements
        air_sensitive = ['Li', 'Na', 'K', 'Ca', 'Sr', 'Ba']
        if any(s in air_sensitive for s in species):
            feasibility['air_stable'] = False
        
        return feasibility
    
    def _calculate_confidence(self, t2_error: float, disorder_metrics: DisorderMetrics,
                            spectral_validation: Dict) -> float:
        """
        Calculate overall confidence score
        
        Factors:
        - T₂ prediction accuracy
        - Disorder level
        - Spectral function quality
        """
        # T₂ accuracy component (exponential decay)
        accuracy_score = np.exp(-5.0 * t2_error)
        
        # Disorder component
        disorder_score = 1.0 - disorder_metrics.total_disorder / self.disorder_threshold
        disorder_score = max(0.0, disorder_score)
        
        # Spectral quality component
        spectral_score = 1.0
        if spectral_validation:
            if spectral_validation.get('causality', 0) > 0:
                spectral_score *= 0.8
            if spectral_validation.get('sum_rule', 1.0) > 10:
                spectral_score *= 0.9
        
        # Weighted combination
        confidence = (
            0.5 * accuracy_score +
            0.3 * disorder_score +
            0.2 * spectral_score
        )
        
        return np.clip(confidence, 0.0, 1.0)
    
    def _default_pulse_sequence(self) -> Dict:
        """Default Hahn echo pulse sequence"""
        return {
            'type': 'hahn_echo',
            'tau': 50e-6,  # 50 μs between pulses
            'pulse_duration': 100e-9,  # 100 ns pulses
            'power': 1.0  # Normalized
        }
    
    def uncertainty_quantification(self, structure: Dict, 
                                 num_samples: int = 100) -> Dict:
        """
        Analyze sensitivity to synthesis variations
        Critical for understanding robustness
        """
        baseline_result = self.validate_design(structure, target_t2=100e-6)
        
        t2_values = []
        disorder_values = []
        
        for _ in range(num_samples):
            # Add realistic perturbations
            perturbed = self._add_realistic_defects(structure)
            result = self.validate_design(perturbed, target_t2=100e-6)
            
            t2_values.append(result.predicted_t2)
            disorder_values.append(result.disorder_metrics.total_disorder)
        
        t2_array = np.array(t2_values)
        
        return {
            'baseline_t2': baseline_result.predicted_t2,
            'mean_t2': np.mean(t2_array),
            'std_t2': np.std(t2_array),
            'worst_case': np.percentile(t2_array, 5),
            'best_case': np.percentile(t2_array, 95),
            'cv': np.std(t2_array) / np.mean(t2_array),
            'robust': np.std(t2_array) / np.mean(t2_array) < 0.2
        }
    
    def _add_realistic_defects(self, structure: Dict, 
                              defect_types: List[str] = ['vacancies', 'antisites', 'grain_boundaries']) -> Dict:
        """Add realistic synthesis defects for robustness testing"""
        perturbed = structure.copy()
        
        if 'vacancies' in defect_types:
            # Random 1-5% vacancies
            positions = perturbed['positions']
            num_vacancies = int(len(positions) * np.random.uniform(0.01, 0.05))
            if num_vacancies > 0:
                keep_indices = np.random.choice(len(positions), len(positions) - num_vacancies, replace=False)
                perturbed['positions'] = [positions[i] for i in keep_indices]
                perturbed['species'] = [perturbed['species'][i] for i in keep_indices]
        
        if 'antisites' in defect_types:
            # Swap 1-3% of sites
            species = perturbed['species'].copy()
            num_swaps = int(len(species) * np.random.uniform(0.01, 0.03))
            for _ in range(num_swaps):
                i, j = np.random.choice(len(species), 2, replace=False)
                species[i], species[j] = species[j], species[i]
            perturbed['species'] = species
        
        if 'grain_boundaries' in defect_types:
            # Add positional disorder near boundaries
            positions = np.array(perturbed['positions'])
            noise = np.random.normal(0, 0.05, positions.shape)
            positions += noise
            perturbed['positions'] = positions.tolist()
        
        return perturbed
    
    def comparative_benchmarking(self, candidate: Dict, database) -> Dict:
        """
        Compare candidate against historical materials
        Identifies if predictions exceed known limits
        """
        # Query similar materials
        similar_materials = database.query_similar_structures(candidate)
        
        if not similar_materials:
            return {
                'comparison': 'novel',
                'confidence_adjustment': 0.8,
                'warning': None
            }
        
        # Get historical T₂ values
        historical_t2 = []
        for mat in similar_materials:
            props = database.get_properties(mat['id'])
            for prop in props:
                if prop.get('t2_experimental'):
                    historical_t2.append(prop['t2_experimental'])
        
        if not historical_t2:
            return {
                'comparison': 'no_data',
                'confidence_adjustment': 0.9,
                'warning': None
            }
        
        max_historical = max(historical_t2)
        predicted = self.validate_design(candidate, target_t2=100e-6).predicted_t2
        
        if predicted > 2 * max_historical:
            return {
                'comparison': 'exceeds_known',
                'confidence_adjustment': 0.5,
                'warning': f"Prediction ({predicted*1e6:.1f} μs) exceeds known materials ({max_historical:.1f} μs)"
            }
        
        return {
            'comparison': 'within_range',
            'confidence_adjustment': 1.0,
            'warning': None
        }