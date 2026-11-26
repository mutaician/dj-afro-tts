#!/usr/bin/env bash
# Morning: finish the Gemini runs (free tier = 25 requests/model/day, resets ~11:00 EAT), then rescore + rebuild reports/asr.html.
cd "$(dirname "$0")/.." || exit 1
uv run python scripts/asr_api.py gemini --model gemini-3.5-transcribe --key-env GEMINI_API_KEY_1_free --sleep 4
uv run python scripts/asr_api.py gemini --model gemini-3.7-flash --thinking low --key-env GEMINI_API_KEY_1_free --sleep 4 --limit 25
uv run python scripts/asr_score.py
