# Bikes

A Python package for statistical modeling and impact analysis of a bike charity program.

## Overview

This package provides tools for analyzing the impact of a bike charity programs on cycling behavior. It includes various statistical models for evaluating program effectiveness, including:

- **Partial Pooled Models**: Bayesian models with hierarchical structure for different settings
- **Pooled Models**: Standard regression models for impact analysis
- **Poisson and Gaussian Models**: Different distributional assumptions for count and continuous outcomes

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/kuperov/bikes.git
cd bikes

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Using pip

```bash
!pip install git+https://github.com/kuperov/bikes.git
```

## Dependencies

The package requires Python 3.12+ and the following dependencies:

- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical computing
- `pymc>=5.0.0` - Bayesian modeling
- `patsy>=0.5.0` - Formula interface
- `scipy>=1.10.0` - Scientific computing
- `arviz>=0.15.0` - Bayesian analysis visualization
- `xarray>=2023.0.0` - Multi-dimensional arrays
- `pytensor>=2.14.0` - Tensor operations

## Usage

### Basic Usage

```python
import bikes
from bikes import load_data, PartialPooledPoissonModel

# Load data
data = load_data()

# Create and fit a model
model = PartialPooledPoissonModel(
    formula="survey_rides ~ baseline_rides + log_inc + Cycle_per_k",
    data=data
)

# Fit the model
trace = model.fit_within_sample_model()

# Make predictions
predictions = model.predict(trace)
```

### Command Line Interface

The package includes a CLI for basic operations:

```bash
# Show version
bikes version

# Load data (requires data files in current directory)
bikes load

# Get help
bikes --help
```

### Available Models

#### Partial Pooled Models
- `PartialPooledPoissonModel`: Poisson regression with hierarchical structure
- `PartialPooledGaussianModel`: Gaussian regression with hierarchical structure

#### Pooled Models  
- `PooledPoissonModel`: Standard Poisson regression
- `PooledGaussianModel`: Standard Gaussian regression
- `PooledGaussianImpactModel`: Gaussian model for impact analysis


### Project Structure

```
bikes/
├── __init__.py          # Package initialization and exports
├── cli.py              # Command-line interface
├── data.py             # Data loading and processing functions
├── partial.py          # Partial pooled model base classes
├── pooled.py           # Pooled model implementations
├── partial_gaussian.py # Gaussian partial pooled models
├── poisson_partial.py  # Poisson partial pooled models
└── pooled_impact.py    # Impact analysis models
```

## Data Privacy

This repository contains no identifiable data. All data are stored separately and accessed through the provided data loading functions.
