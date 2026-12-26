"""Shared, model-independent configuration for the ablation grid."""

CONFIGS = {
    "A": {"context": False, "sources": ["synthetic"]},
    "B": {"context": True, "sources": ["synthetic"]},
    "C": {"context": True, "sources": ["natural"]},
    "D": {"context": True, "sources": ["synthetic", "natural"]},
}
