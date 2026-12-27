"""Local, read-only board-centre audit. It cannot authorize a metric profile."""
from .analysis import diagnose
from .native import check_joined
from .reference import Tape, separate

__all__ = ("Tape", "diagnose", "check_joined", "separate")
