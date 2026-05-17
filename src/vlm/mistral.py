from .base import BaseVLM, AnalysisResult, ANALYSIS_PROMPT, TRIAGE_PROMPT, frame_to_base64
import time
import os
import logging
import cv2
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)


class BaseVLM(ABC):
    """All VLM adapters implement this interface."""

    name: str = "base"
    supports_vision: bool = True

    @abstractmethod
    def analyze_frames(
        self,
        frames: list[np.ndarray],
        prompt: str = ANALYSIS_PROMPT,
        max_tokens: int = 1024,
    ) -> AnalysisResult:
        """Send frames to the model and return a structured AnalysisResult."""
        ...

    def triage_frame(self, frame: np.ndarray) -> tuple[bool, float]:
        """
        Lightweight check: does this frame contain an incident?
        Returns (incident_detected, confidence).
        Default implementation calls analyze_frames with triage prompt.
        Override in subclass for cheaper single-frame triage.
        """
        result = self.analyze_frames([frame], prompt=TRIAGE_PROMPT, max_tokens=128)
        return result.incident_detected, result.confidence_score

    def _parse_json_response(self, text: str) -> dict:
        """Safely parse JSON from model response, stripping markdown fences."""
        import json
        import re
        # Strip ```json ... ``` fences if present
        text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from model response: %s", text[:200])
            return {}

    def _build_result(self, parsed: dict, model: str, tokens: dict, latency: float) -> AnalysisResult:
        result = AnalysisResult(
            incident_detected=parsed.get("incident_detected", False),
            incident_type=parsed.get("incident_type", ""),
            severity=parsed.get("severity", "UNKNOWN"),
            description=parsed.get("description", ""),
            parties_involved=parsed.get("parties_involved", []),
            recommended_action=parsed.get("recommended_action", ""),
            confidence_score=float(parsed.get("confidence_score", parsed.get("confidence", 0.0))),
            model_used=model,
            tokens_used=tokens,
            latency_ms=latency,
        )
        result.cost_usd = result.estimated_cost()
        return result


