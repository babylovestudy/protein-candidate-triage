"""Deep learning models for protein property prediction."""

from .fusion import MultiTaskFusionModel
from .gnn import ProteinGNN

__all__ = ["MultiTaskFusionModel", "ProteinGNN"]
