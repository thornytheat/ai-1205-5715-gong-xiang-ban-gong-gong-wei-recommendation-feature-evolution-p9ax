"""Public surface of the Welford desk density normalizer."""

from cowork_desk_feats.desk_density_norm.contracts import (
    DensityNormalizationReport,
    NormalizedRow,
    OccupancyObservation,
)
from cowork_desk_feats.desk_density_norm.service import DeskDensityNormService

__all__ = [
    "DensityNormalizationReport",
    "DeskDensityNormService",
    "NormalizedRow",
    "OccupancyObservation",
]
