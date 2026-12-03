import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from google.genai import errors, types

from qa import client, GENERATION_CONFIG

IMAGE = "data/Flicker8k_Dataset/1000268201_693b08cb0e.jpg"
QUESTION = "What is the girl wearing?"

CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
]

image_part = types.Part.from_bytes(data=Path(IMAGE).read_bytes(), mime_type="image/jpeg")

print(f"Q: {QUESTION}\n")
print(f"{'model':<28}{'result':<10}{'time':>7}   answer")
print("-" * 90)

for model in CANDIDATES:
    start = time.perf_counter()
    try:
        r = client.models.generate_content(
            model=model, contents=[image_part, QUESTION], config=GENERATION_CONFIG,
        )
        result, answer = "OK", r.text.strip().replace("\n", " ")[:45]
    except (errors.ServerError, errors.ClientError) as e:
        result, answer = str(e.code), ""
    except Exception as e:
        result, answer = type(e).__name__[:9], ""
    print(f"{model:<28}{result:<10}{time.perf_counter() - start:>6.1f}s   {answer}")