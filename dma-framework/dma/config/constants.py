"""
Physical constants and conversion factors for DMA Framework
"""

import numpy as np


class PhysicsConstants:
    """Physical constants in SI units"""
    
    # Fundamental constants
    HBAR = 1.054571817e-34  # J·s (reduced Planck constant)
    KB = 1.380649e-23  # J/K (Boltzmann constant)
    MU_B = 9.2740100783e-24  # J/T (Bohr magneton)
    MU_0 = 1.25663706212e-6  # N/A² (vacuum permeability)
    E = 1.602176634e-19  # C (elementary charge)
    ME = 9.1093837015e-31  # kg (electron mass)
    C = 299792458  # m/s (speed of light)
    
    # Conversion factors
    EV_TO_J = 1.602176634e-19  # eV to Joules
    J_TO_EV = 1 / EV_TO_J  # Joules to eV
    THZ_TO_HZ = 1e12  # THz to Hz
    HZ_TO_THZ = 1e-12  # Hz to THz
    ANGSTROM_TO_M = 1e-10  # Angstrom to meters
    M_TO_ANGSTROM = 1e10  # meters to Angstrom
    
    # Spectral function units
    THZ_TO_RAD_PER_S = 2 * np.pi * THZ_TO_HZ  # THz to rad/s
    RAD_PER_S_TO_THZ = 1 / THZ_TO_RAD_PER_S  # rad/s to THz
    
    # Time units
    PS_TO_S = 1e-12  # picoseconds to seconds
    S_TO_PS = 1e12  # seconds to picoseconds
    US_TO_S = 1e-6  # microseconds to seconds
    S_TO_US = 1e6  # seconds to microseconds
    
    # Temperature conversion
    @staticmethod
    def kelvin_to_energy(T):
        """Convert temperature (K) to energy (eV)"""
        return PhysicsConstants.KB * T * PhysicsConstants.J_TO_EV
    
    @staticmethod
    def energy_to_kelvin(E):
        """Convert energy (eV) to temperature (K)"""
        return E * PhysicsConstants.EV_TO_J / PhysicsConstants.KB
    
    # Magnetic field conversion
    @staticmethod
    def tesla_to_energy(B):
        """Convert magnetic field (T) to Zeeman energy (eV)"""
        return PhysicsConstants.MU_B * B * PhysicsConstants.J_TO_EV
    
    # Frequency-energy conversion
    @staticmethod
    def frequency_to_energy(freq_hz):
        """Convert frequency (Hz) to energy (eV)"""
        return PhysicsConstants.HBAR * 2 * np.pi * freq_hz * PhysicsConstants.J_TO_EV
    
    @staticmethod
    def energy_to_frequency(energy_ev):
        """Convert energy (eV) to frequency (Hz)"""
        return energy_ev * PhysicsConstants.EV_TO_J / (PhysicsConstants.HBAR * 2 * np.pi)


class SpectralConstants:
    """Constants specific to spectral functions"""
    
    # Frequency grid parameters
    FREQ_MIN = 0.01  # THz
    FREQ_MAX = 10.0  # THz
    NUM_FREQ_POINTS = 1000
    
    # Default frequency grid
    DEFAULT_FREQ_GRID = np.logspace(
        np.log10(FREQ_MIN),
        np.log10(FREQ_MAX),
        NUM_FREQ_POINTS
    )
    
    # Spectral function constraints
    MIN_SPECTRAL_WEIGHT = 1e-10  # Minimum allowed J(ω) value
    MAX_SPECTRAL_WEIGHT = 1e3  # Maximum allowed J(ω) value
    
    # Integration parameters
    INTEGRATION_RTOL = 1e-6
    INTEGRATION_ATOL = 1e-10
    
    # Cutoff parameters
    HIGH_FREQ_CUTOFF = 5.0  # THz (for Ohmic bath)
    LOW_FREQ_CUTOFF = 0.1  # THz (to avoid divergence)


class MaterialConstants:
    """Constants for materials and structures"""
    
    # Lattice parameters
    MIN_LATTICE_PARAM = 2.0  # Angstrom
    MAX_LATTICE_PARAM = 50.0  # Angstrom
    
    # Atomic distances
    MIN_BOND_LENGTH = 0.5  # Angstrom
    MAX_BOND_LENGTH = 5.0  # Angstrom
    
    # Coordination
    MAX_COORDINATION_NUMBER = 12
    
    # Disorder parameters
    MAX_POSITIONAL_DISORDER = 0.5  # Angstrom
    MAX_MAGNETIC_DISORDER = 0.3  # fraction
    
    # Common spin values
    SPIN_VALUES = {
        'Gd': 7/2,
        'Eu': 7/2,
        'Tb': 6,
        'Dy': 15/2,
        'Ho': 8,
        'Er': 15/2,
        'Tm': 6,
        'Yb': 7/2,
        'Ce': 1/2,
        'Pr': 4,
        'Nd': 9/2,
        'Sm': 5/2
    }
    
    # Gyromagnetic ratios (in units of μB/ℏ)
    GYROMAGNETIC_RATIOS = {
        'electron': 2.0023,
        'Gd': 2.0,
        'Eu': 2.0,
        'default': 2.0
    }