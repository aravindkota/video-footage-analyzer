from .base import BaseVLM, AnalysisResult, ANALYSIS_PROMPT, TRIAGE_PROMPT, frame_to_base64
import time
import os
import logging
import cv2
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)

# Helper: frame encoding
