"""Public surface of the batch-invariant vector assembler."""

from cowork_desk_feats.cowork_vector_assembler.contracts import (
    AssembledVectorRow,
    BatchParityReport,
    DeskFeatureInputRow,
    VectorPacket,
)
from cowork_desk_feats.cowork_vector_assembler.vector_packer import (
    CoworkVectorAssemblerService,
    deterministic_amenity_embedding,
)

__all__ = [
    "AssembledVectorRow",
    "BatchParityReport",
    "CoworkVectorAssemblerService",
    "DeskFeatureInputRow",
    "VectorPacket",
    "deterministic_amenity_embedding",
]
