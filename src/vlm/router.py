from typing import Optional
import logging
import numpy as np
from .base import AnalysisResult, ANALYSIS_PROMPT
from .claude import ClaudeVLM
from .openai_vlm import OpenAIVLM
from .gemini import GeminiVLM
from .llava import LLaVAVLM
from .moondream import MoondreamVLM
from .mistral import MistralLLM

logger = logging.getLogger(__name__)

# Anthropic Claude adapter

# --- Router ---

class ClaudeVLM(BaseVLM):
    """
    Anthropic Claude vision adapter.

    Models:
      claude-haiku-3    — cheapest, fast triage (~$0.25/M input tokens)
      claude-sonnet-4   — balanced accuracy/cost (recommended default)
      claude-opus-4     — most accurate, most expensive
    """

    name = "claude"
    supports_vision = True

    def __init__(self, model: str = "claude-sonnet-4", api_key: Optional[str] = None):
        try:
            import anthropic
        except ImportError:
            raise ImportError("Run: pip install anthropic")
        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    def analyze_frames(self, frames, prompt=ANALYSIS_PROMPT, max_tokens=1024):
        content = []
        for frame in frames:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": frame_to_base64(frame),
                },
            })
        content.append({"type": "text", "text": prompt})

        t0 = time.time()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        latency = (time.time() - t0) * 1000

        raw = response.content[0].text
        parsed = self._parse_json_response(raw)
        tokens = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        result = self._build_result(parsed, self.model, tokens, latency)
        result.raw_response = raw
        return result

    def triage_frame(self, frame):
        """Use Haiku for cheap triage regardless of the configured analysis model."""
        haiku = ClaudeVLM(model="claude-haiku-3", api_key=self.client.api_key)
        result = haiku.analyze_frames([frame], prompt=TRIAGE_PROMPT, max_tokens=128)
        return result.incident_detected, result.confidence_score



# --- Cost Estimation ---
# OpenAI GPT-4V adapter
