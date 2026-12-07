"""Public surface of the feature-view generation vault."""

from cowork_desk_feats.hub_schema_vault.contracts import (
    BridgeResult,
    BridgeTransformRule,
    FeatureSlotSpec,
    FeatureViewGeneration,
    SwitchReceipt,
)
from cowork_desk_feats.hub_schema_vault.service import HubSchemaVaultService

__all__ = [
    "BridgeResult",
    "BridgeTransformRule",
    "FeatureSlotSpec",
    "FeatureViewGeneration",
    "HubSchemaVaultService",
    "SwitchReceipt",
]
