"""
Bikes - Impact analysis for a bike charity

This package provides statistical models and analysis tools for evaluating
the impact of bike charity programs on cycling behavior.
"""

__version__ = "0.1.0"
__author__ = "Bike Charity Analysis Team"

# Import main classes for easy access
from .data import get_google_sheets_data, save_data, load_data
from .partial import PartialPooledModel
from .poisson import PartialPooledPoissonModel
from .pooled import PooledModel, PooledPoissonModel, PooledGaussianModel
from .partial_gaussian import PartialPooledGaussianModel, PartialPooledGaussianImpactModel
from .poisson_partial import PartialPooledPoissonModel as PoissonPartialModel
from .pooled_impact import PooledImpactModel

__all__ = [
    # Data functions
    "get_google_sheets_data",
    "save_data", 
    "load_data",
    # Model classes
    "PartialPooledModel",
    "PartialPooledPoissonModel",
    "PartialPooledGaussianImpactModel",
    "PartialPooledGaussianModel",
    "PoissonPartialModel",
    "PooledModel",
    "PooledPoissonModel", 
    "PooledGaussianModel",
    "PooledImpactModel",
    "PooledImpactGaussianModel",
]
