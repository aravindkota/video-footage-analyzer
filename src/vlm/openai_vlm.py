from .base import BaseVLM, AnalysisResult, ANALYSIS_PROMPT, TRIAGE_PROMPT, frame_to_base64
import time
import os
import logging
import cv2
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)


TRIAGE_PROMPT = """You are a traffic safety AI. Look at this video frame.
Answer ONLY with a JSON object, no extra text:
{
  "incident_detected": true or false,
  "confidence": 0.0 to 1.0,
  "reason": "one sentence"
}
Incident means: collision, near-miss, vehicle off-road, pedestrian struck, or any road safety event."""

ANALYSIS_PROMPT = """You are an expert traffic incident analyst. Analyze this video frame (or frames) and produce a structured incident report.
Return ONLY valid JSON, no markdown or extra text:
{
  "incident_detected": true or false,
  "incident_type": "collision | near-miss | pedestrian | vehicle_off_road | hazard | none",
  "severity": "LOW | MEDIUM | HIGH | CRITICAL",
  "description": "2-4 sentence narrative of what happened",
  "parties_involved": ["vehicle 1 description", "vehicle 2 description", ...],
  "recommended_action": "what emergency/operations should do",
  "confidence_score": 0.0 to 1.0
}"""


