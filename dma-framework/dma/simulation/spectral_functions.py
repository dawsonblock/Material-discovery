"""
Spectral function generation and manipulation
"""

import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from scipy.integrate import simps

from ..config.constants import SpectralConstants


class SpectralFunctionGenerator:
    """
    Generate and manipulate J(ω) spectral functions
    These are the "material genes" that encode quantum properties
    """
    
    def __init__(self, num_frequencies: int = 1000):
        """
        Initialize spectral function generator
        
        Args:
            num_frequencies: Number of frequency points
        """
        self.num_frequencies = num_frequencies
        
        # Frequency grid (log scale from 0.001 to 1000 meV)
        self.omega = np.logspace(
            np.log10(SpectralConstants.FREQ_MIN),
            np.log10(SpectralConstants.FREQ_MAX),
            num_frequencies
        )
    
    def generate_lorentzian(self, center: float, width: float, 
                           amplitude: float) -> np.ndarray:
        """
        Generate single Lorentzian peak
        
        L(ω) = A * Γ / ((ω - ω₀)² + Γ²)
        
        Args:
            center: Peak center frequency (meV)
            width: Peak width (HWHM) (meV)
            amplitude: Peak amplitude
            
        Returns:
            J(ω) array
        """
        return amplitude * width / ((self.omega - center)**2 + width**2)
    
    def generate_multi_lorentzian(self, centers: List[float], 
                                  widths: List[float],
                                  amplitudes: List[float]) -> np.ndarray:
        """
        Generate J(ω) as sum of Lorentzians
        
        This is the standard model for quantum bath spectral functions
        
        Args:
            centers: List of peak centers (meV)
            widths: List of peak widths (meV)
            amplitudes: List of peak amplitudes
            
        Returns:
            J(ω) array
        """
        J_omega = np.zeros_like(self.omega)
        
        for center, width, amplitude in zip(centers, widths, amplitudes):
            J_omega += self.generate_lorentzian(center, width, amplitude)
        
        return J_omega
    
    def generate_ohmic(self, cutoff: float, alpha: float = 1.0) -> np.ndarray:
        """
        Generate Ohmic spectral function with exponential cutoff
        
        J(ω) = α * ω * exp(-ω/ω_c)
        
        Args:
            cutoff: Cutoff frequency ω_c (meV)
            alpha: Coupling strength
            
        Returns:
            J(ω) array
        """
        return alpha * self.omega * np.exp(-self.omega / cutoff)
    
    def generate_super_ohmic(self, cutoff: float, n: int = 3, 
                            alpha: float = 1.0) -> np.ndarray:
        """
        Generate super-Ohmic spectral function
        
        J(ω) = α * ω^n * exp(-ω/ω_c)
        
        Args:
            cutoff: Cutoff frequency (meV)
            n: Power law exponent (n > 1)
            alpha: Coupling strength
            
        Returns:
            J(ω) array
        """
        return alpha * (self.omega**n) * np.exp(-self.omega / cutoff)
    
    def fit_lorentzians(self, J_omega: np.ndarray, 
                       num_peaks: Optional[int] = None,
                       prominence_threshold: float = 0.1) -> Dict:
        """
        Fit measured J(ω) to sum of Lorentzians
        
        This decomposes complex spectra into physical modes
        
        Args:
            J_omega: Spectral function to fit
            num_peaks: Number of peaks (auto-detect if None)
            prominence_threshold: Minimum peak prominence (fraction of max)
            
        Returns:
            Dict with 'centers', 'widths', 'amplitudes', 'fit_quality'
        """
        # Find peaks automatically if num_peaks not specified
        if num_peaks is None:
            peaks, properties = find_peaks(
                J_omega, 
                prominence=prominence_threshold * np.max(J_omega),
                width=2  # Minimum peak width in points
            )
            
            if len(peaks) == 0:
                # No clear peaks, assume single broad peak
                peaks = [np.argmax(J_omega)]
            
            num_peaks = len(peaks)
            initial_centers = self.omega[peaks]
        else:
            # Evenly space initial guesses in log space
            peak_indices = np.linspace(0, len(self.omega)-1, num_peaks).astype(int)
            initial_centers = self.omega[peak_indices]
        
        # Initial guesses
        initial_widths = np.ones(num_peaks) * 1.0  # 1 meV width
        initial_amplitudes = np.ones(num_peaks) * np.max(J_omega) / num_peaks
        
        # Flatten parameters for optimization
        initial_params = np.concatenate([
            initial_centers,
            initial_widths,
            initial_amplitudes
        ])
        
        # Define fitting function
        def multi_lorentzian(omega, *params):
            n = len(params) // 3
            centers = params[:n]
            widths = params[n:2*n]
            amplitudes = params[2*n:]
            
            result = np.zeros_like(omega)
            for c, w, a in zip(centers, widths, amplitudes):
                result += a * w / ((omega - c)**2 + w**2)
            return result
        
        # Set bounds
        lower_bounds = np.concatenate([
            np.ones(num_peaks) * self.omega.min(),  # Centers
            np.ones(num_peaks) * 0.1,               # Widths
            np.zeros(num_peaks)                     # Amplitudes
        ])
        
        upper_bounds = np.concatenate([
            np.ones(num_peaks) * self.omega.max(),  # Centers
            np.ones(num_peaks) * 100,               # Widths
            np.ones(num_peaks) * np.max(J_omega) * 2  # Amplitudes
        ])
        
        # Fit with error handling
        try:
            popt, pcov = curve_fit(
                multi_lorentzian,
                self.omega,
                J_omega,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                maxfev=10000
            )
            
            # Extract fitted parameters
            n = num_peaks
            fitted_centers = popt[:n]
            fitted_widths = popt[n:2*n]
            fitted_amplitudes = popt[2*n:]
            
            # Calculate fit quality
            fitted_curve = multi_lorentzian(self.omega, *popt)
            r_squared = self._calculate_r_squared(J_omega, fitted_curve)
            
            # Sort by center frequency
            sort_idx = np.argsort(fitted_centers)
            
            return {
                'centers': fitted_centers[sort_idx],
                'widths': fitted_widths[sort_idx],
                'amplitudes': fitted_amplitudes[sort_idx],
                'fit_quality': r_squared,
                'fitted_curve': fitted_curve,
                'num_peaks': num_peaks
            }
            
        except Exception as e:
            print(f"Fitting failed: {e}")
            # Return initial guesses
            return {
                'centers': initial_centers,
                'widths': initial_widths,
                'amplitudes': initial_amplitudes,
                'fit_quality': 0.0,
                'fitted_curve': None,
                'num_peaks': num_peaks
            }
    
    def _calculate_r_squared(self, observed: np.ndarray, predicted: np.ndarray) -> float:
        """Calculate R² goodness of fit"""
        ss_res = np.sum((observed - predicted)**2)
        ss_tot = np.sum((observed - np.mean(observed))**2)
        return 1 - (ss_res / (ss_tot + 1e-10))
    
    def calculate_spectral_moments(self, J_omega: np.ndarray) -> Dict:
        """
        Calculate spectral moments for characterization
        
        n-th moment: ⟨ω^n⟩ = ∫ ω^n J(ω) dω / ∫ J(ω) dω
        
        These moments encode key physics:
        - 0th moment: Total coupling strength
        - 1st moment: Mean frequency
        - 2nd moment: Frequency spread
        
        Args:
            J_omega: Spectral function
            
        Returns:
            Dict with moments and derived quantities
        """
        # Normalization (0th moment)
        norm = simps(J_omega, self.omega)
        
        if norm < 1e-12:
            return {
                'norm': 0.0,
                'mean': 0.0,
                'variance': 0.0,
                'std': 0.0,
                'skewness': 0.0,
                'effective_cutoff': 0.0
            }
        
        # 1st moment: Mean frequency
        mean = simps(self.omega * J_omega, self.omega) / norm
        
        # 2nd moment: Variance
        variance = simps((self.omega - mean)**2 * J_omega, self.omega) / norm
        std = np.sqrt(variance)
        
        # 3rd moment: Skewness
        if variance > 1e-12:
            skewness = simps((self.omega - mean)**3 * J_omega, self.omega) / (norm * variance**1.5)
        else:
            skewness = 0.0
        
        # Effective cutoff (where J(ω) drops to 10% of max)
        j_max = np.max(J_omega)
        cutoff_idx = np.where(J_omega < 0.1 * j_max)[0]
        if len(cutoff_idx) > 0:
            effective_cutoff = self.omega[cutoff_idx[0]]
        else:
            effective_cutoff = self.omega[-1]
        
        return {
            'norm': norm,
            'mean': mean,
            'variance': variance,
            'std': std,
            'skewness': skewness,
            'effective_cutoff': effective_cutoff
        }
    
    def validate_spectral_function(self, J_omega: np.ndarray) -> Dict:
        """
        Validate physical properties of spectral function
        
        Checks:
        - Positivity
        - Finite integral (sum rule)
        - Reasonable shape
        - Causality constraints
        
        Args:
            J_omega: Spectral function to validate
            
        Returns:
            Dict with validation results
        """
        validation = {
            'valid': True,
            'positivity': True,
            'sum_rule': True,
            'causality': True,
            'shape': True,
            'errors': []
        }
        
        # Check positivity
        if np.any(J_omega < -1e-10):
            validation['valid'] = False
            validation['positivity'] = False
            validation['errors'].append("Negative spectral density")
        
        # Check sum rule (finite integral)
        integral = simps(J_omega, self.omega)
        if not np.isfinite(integral):
            validation['valid'] = False
            validation['sum_rule'] = False
            validation['errors'].append("Infinite integral")
        elif integral <= 0:
            validation['valid'] = False
            validation['sum_rule'] = False
            validation['errors'].append("Zero or negative integral")
        
        # Check reasonable shape
        if np.max(J_omega) > 1000 * np.mean(J_omega[J_omega > 0]):
            validation['valid'] = False
            validation['shape'] = False
            validation['errors'].append("Unrealistic sharp peaks")
        
        # Simplified causality check (high-frequency behavior)
        high_freq_idx = self.omega > 100  # Above 100 meV
        if np.any(high_freq_idx):
            high_freq_behavior = J_omega[high_freq_idx]
            if np.mean(high_freq_behavior) > np.mean(J_omega):
                validation['valid'] = False
                validation['causality'] = False
                validation['errors'].append("Unphysical high-frequency growth")
        
        validation['integral'] = integral if np.isfinite(integral) else None
        
        return validation
    
    def interpolate_spectrum(self, J_omega: np.ndarray, 
                            omega_old: np.ndarray,
                            kind: str = 'cubic') -> np.ndarray:
        """
        Interpolate spectrum to standard frequency grid
        
        Args:
            J_omega: Spectral function values
            omega_old: Original frequency grid
            kind: Interpolation type ('linear', 'cubic', 'log')
            
        Returns:
            Interpolated J(ω) on self.omega grid
        """
        from scipy.interpolate import interp1d
        
        if kind == 'log':
            # Interpolate in log-log space for better accuracy
            log_omega_old = np.log10(omega_old + 1e-10)
            log_omega_new = np.log10(self.omega + 1e-10)
            log_j_omega = np.log10(J_omega + 1e-10)
            
            f = interp1d(log_omega_old, log_j_omega, 
                        kind='linear', bounds_error=False, 
                        fill_value=(log_j_omega[0], log_j_omega[-1]))
            
            log_j_interp = f(log_omega_new)
            return 10**log_j_interp
        else:
            # Direct interpolation
            f = interp1d(omega_old, J_omega, kind=kind, 
                        bounds_error=False, fill_value=(0, 0))
            return f(self.omega)
    
    def compute_t2_from_spectrum(self, J_omega: np.ndarray, 
                                temperature: float = 4.0) -> float:
        """
        Estimate T₂ directly from spectral function
        
        Uses simplified Redfield theory:
        1/T₂ ∝ ∫ J(ω) coth(ℏω/2kT) dω
        
        Args:
            J_omega: Spectral function
            temperature: Temperature (K)
            
        Returns:
            Estimated T₂ (seconds)
        """
        from ..config.constants import PhysicsConstants
        pc = PhysicsConstants()
        
        # Convert frequency to energy
        omega_joules = self.omega * 1e-3 * pc.EV_TO_J  # meV to Joules
        
        # Thermal factor
        x = omega_joules / (2 * pc.KB * temperature)
        
        # Avoid numerical issues
        with np.errstate(over='ignore', invalid='ignore'):
            coth = 1.0 / np.tanh(x)
            coth = np.nan_to_num(coth, nan=1.0, posinf=1.0)
        
        # Decoherence rate
        integrand = J_omega * coth
        rate = simps(integrand, self.omega) * 1e6  # Empirical scaling
        
        if rate <= 0:
            return 1e-3  # Default 1 ms
        
        T2 = 1.0 / rate
        
        # Physical bounds
        return np.clip(T2, 1e-9, 1e-3)  # 1 ns to 1 ms