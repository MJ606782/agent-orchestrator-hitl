import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_GENAI_API_KEY"))

FALLBACK_MODELS = [
    os.getenv("MODEL_NAME", "gemini-3.5-flash-lite"),
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


def generate_with_fallback(contents, config=None):
    """Call Gemini with exponential backoff and automatic model fallback on 503/429."""
    last_error = None
    for model_name in dict.fromkeys(FALLBACK_MODELS):
        for attempt in range(3):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except APIError as exc:
                last_error = exc
                if exc.code in (429, 503):
                    wait_sec = 2 ** (attempt + 1)
                    print(f"[LLM] {model_name} returned {exc.code}; retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise
    raise last_error