"""Single-process comparison entry point. Keep the two original references live.

The implementation is shared with the explicit V19 provider. Its unmodified
fallback functions must be bound before a verifier temporarily installs hooks.
"""
from geometry_v11.v19.cold_groups import modes, triples, _fit_groups

__all__ = ("modes", "triples", "_fit_groups")
