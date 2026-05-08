"""CARD-STAMP — Complexity-Adaptive Rate-Distortion Sparse Token-Adaptive Meta-Prompting.

A hybrid prompt optimizer combining RDRPE's compression with STAMP's expansion,
routing mutations per failure cluster based on adaptive beta (compression pressure).
"""

from card_stamp.config import CardStampConfig
from card_stamp.optimizer import CardStampOptimizer

__all__ = ["CardStampConfig", "CardStampOptimizer"]
