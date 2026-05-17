# VLM Accident Report Generator

An AI-powered system that ingests live or recorded video feeds and automatically generates structured, timestamped incident reports using Vision Language Models (VLMs).

## Installation

1. `python -m venv venv`
2. Activate venv
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and fill API keys.

## Run

```bash
python -m src.pipeline --source youtube --url '<youtube_url>' --provider claude
```
