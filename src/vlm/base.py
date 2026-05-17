"""
vlm_library.py
==============
Pluggable VLM / LLM provider library for the Accident Report Generator.

Supports:
  Cloud VLMs : Claude (Anthropic), GPT-4V (OpenAI), Gemini (Google)
  Local VLMs : LLaVA, Moondream (via HuggingFace Transformers)
  Text LLMs  : Claude Haiku, GPT-4o-mini, Mistral (for triage / cheap tasks)

Cost-aware tiered routing:
  Tier 1 (Triage)  — cheapest model checks if a frame contains an incident
  Tier 2 (Analysis)— accurate model generates the full report
  Tier 3 (Local)   — free, offline model for air-gapped or budget deployments

Usage:
    from vlm_library import VLMRouter, VLMProvider

    # Single model
    vlm = VLMProvider.get("claude")
    result = vlm.analyze_frames(frames, prompt)

    # Tiered routing (recommended for cost efficiency)
    router = VLMRouter()
    report = router.process(frames)
"""

from __future__ import annotations

import base64
import os
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Pricing reference (per 1M tokens, as of May 2026 — update as needed)
MODEL_COSTS = {
    # Anthropic
    "claude-haiku-3":          {"input": 0.25,   "output": 1.25},
    "claude-sonnet-4":         {"input": 3.00,   "output": 15.00},
    "claude-opus-4":           {"input": 15.00,  "output": 75.00},
    # OpenAI
    "gpt-4o-mini":             {"input": 0.15,   "output": 0.60},
    "gpt-4o":                  {"input": 5.00,   "output": 15.00},
    "gpt-4-turbo":             {"input": 10.00,  "output": 30.00},
    # Google
    "gemini-1.5-flash":        {"input": 0.075,  "output": 0.30},
    "gemini-1.5-pro":          {"input": 3.50,   "output": 10.50},
    # Local (no API cost)
    "llava-1.6":               {"input": 0.00,   "output": 0.00},
    "moondream2":              {"input": 0.00,   "output": 0.00},
    # Mistral (via API)
    "mistral-small":           {"input": 0.20,   "output": 0.60},
    "mistral-large":           {"input": 3.00,   "output": 9.00},
}


# Data structures

# --- Abstract base class ---

@dataclass
class AnalysisResult:
    """Structured output from a VLM analysis call."""
    incident_detected: bool
    incident_type: str = ""
    severity: str = "UNKNOWN"          # LOW | MEDIUM | HIGH | CRITICAL
    description: str = ""
    parties_involved: list[str] = field(default_factory=list)
    recommended_action: str = ""
    confidence_score: float = 0.0
    model_used: str = ""
    tokens_used: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    raw_response: str = ""

    def estimated_cost(self) -> float:
        """Compute USD cost from token counts and MODEL_COSTS table."""
        model = self.model_used
        if model not in MODEL_COSTS:
            return 0.0
        rates = MODEL_COSTS[model]
        inp = self.tokens_used.get("input_tokens", 0)
        out = self.tokens_used.get("output_tokens", 0)
        return (inp * rates["input"] + out * rates["output"]) / 1_000_000


