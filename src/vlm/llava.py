from .base import BaseVLM, AnalysisResult, ANALYSIS_PROMPT, TRIAGE_PROMPT, frame_to_base64
import time
import os
import logging
import cv2
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)


def frame_to_base64(frame: np.ndarray, quality: int = 85) -> str:
    """Convert an OpenCV BGR frame to a base64-encoded JPEG string."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def frames_to_base64_list(frames: list[np.ndarray]) -> list[str]:
    return [frame_to_base64(f) for f in frames]


