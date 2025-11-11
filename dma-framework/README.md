# DMA Framework: Dynamic Materials Architecture

## Inverse Design Framework for Quantum Materials Discovery

The DMA Framework implements a complete inverse design pipeline for discovering quantum materials with targeted spin relaxation times (T₂). It combines physics-informed neural networks, conditional variational autoencoders, and advanced validation through PME simulations.

## Features

- **Physics-Informed Neural Networks**: T₂ → J(ω) spectral function prediction
- **Conditional VAE**: Structure generation from spectral functions
- **PME Simulator**: Validation with disorder analysis
- **Database System**: Complete materials tracking
- **CLI Interface**: Easy-to-use command-line tools
- **Comprehensive Testing**: Full test coverage

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/dma-framework.git
cd dma-framework

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e .
```

## Quick Start

### 1. Initialize Database

```bash
dma init-database
```

### 2. Train Models

```bash
# Train T₂ → J(ω) regressor
dma train --model-type regressor --data-path data/training.npz --save-path models/regressor.pt

# Train conditional VAE
dma train --model-type vae --data-path data/structures.npz --save-path models/vae.pt
```

### 3. Run Inverse Design

```bash
# Design material with target T₂ = 100 μs
dma design --target-t2 100 --regressor-path models/regressor.pt --vae-path models/vae.pt
```

### 4. Validate Results

```bash
# Run PME validation
dma validate --structure-path results/structure.cif --output-path validation/
```

## Architecture

```
dma-framework/
├── dma/
│   ├── config/           # Configuration and constants
│   ├── database/         # Database models and operations
│   ├── models/           # Neural network architectures
│   ├── simulation/       # PME simulator and analysis
│   ├── inverse_design/   # Design pipeline
│   └── cli/              # Command-line interface
├── tests/                # Test suite
├── examples/             # Example notebooks
└── docs/                 # Documentation
```

## Example Usage

### Python API

```python
from dma.inverse_design import InverseDesignPipeline
from dma.config import DMAConfig

# Initialize pipeline
config = DMAConfig()
pipeline = InverseDesignPipeline(config)

# Design material
results = pipeline.design_material(
    target_t2=100.0,  # μs
    num_candidates=10,
    validate=True
)

# Access results
best_material = results['best_candidate']
print(f"Formula: {best_material['formula']}")
print(f"Predicted T₂: {best_material['predicted_t2']:.2f} μs")
print(f"Validation score: {best_material['validation_score']:.3f}")
```

### Database Queries

```python
from dma.database import MaterialsDB

# Initialize database
db = MaterialsDB()

# Query materials by T₂ range
materials = db.query_by_t2_range(50, 150)

# Get spectral functions
spectral_data = db.get_spectral_functions(material_id=1)
```

## Model Details

### Physics-Informed Regressor

- **Architecture**: Multi-scale CNN with physics constraints
- **Input**: T₂ value (scalar)
- **Output**: J(ω) spectral function (1D array)
- **Physics constraints**: Sum rules, positivity, causality

### Conditional VAE

- **Architecture**: Graph-based encoder/decoder
- **Condition**: J(ω) spectral function
- **Output**: Crystal structure (atoms, positions, lattice)
- **Latent space**: 128D with physics-informed regularization

### PME Simulator

- **Method**: Pair-wise Markovian Evolution
- **Features**: Disorder analysis, spectral validation
- **Output**: Simulated T₂, disorder metrics

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## Citation

If you use this framework in your research, please cite:

```bibtex
@article{dma2024,
  title={Dynamic Materials Architecture: Inverse Design for Quantum Materials},
  author={DMA Team},
  journal={Nature Materials},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

- Email: dma@quantummaterials.org
- Issues: https://github.com/yourusername/dma-framework/issues