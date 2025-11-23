import argparse
import os
import json
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv

# Load API key
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set in environment.")

genai.configure(api_key=API_KEY)

# Force JSON output mode
model = genai.GenerativeModel("gemini-2.0-flash")

# --- PROMPTS ---
PROMPT_V1 = """
You are an assistant that analyses the sentiment of a customer support email.
Return strictly a JSON response in this format:

{{
  "sentiment": "positive",
  "confidence": 0.85,
  "reasoning": "User reports an issue and sounds frustrated."
}}

Email Subject: "{subject}"
Email Body: "{body}"
"""

PROMPT_V2 = """
You are an expert sentiment analyst. Analyze the email and return a JSON object ONLY.
Output format:

{{
  "sentiment": "neutral",
  "confidence": 0.65,
  "reasoning": "User describes a feature issue without expressing emotion."
}}

Rules:
- If unsure, choose "neutral" with moderate confidence.
- Confidence must be between 0 and 1.
- No extra text outside JSON.

Email Subject: "{subject}"
Email Body: "{body}"
"""

# --- CALL MODEL ---
def call_gemini(prompt: str) -> dict:
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(temperature=0.2)
    )

    # Try extracting from candidates field
    try:
        txt = response.candidates[0].content.parts[0].text.strip()
    except Exception:
        txt = response.text.strip() if hasattr(response, "text") else ""

    # 🔥 Remove code fences if present
    if txt.startswith("```"):
        txt = txt.replace("```json", "").replace("```", "").strip()

    # Try JSON parsing
    try:
        return json.loads(txt)
    except Exception as e:
        return {
            "sentiment": "unknown",
            "confidence": 0.0,
            "reasoning": f"Parse failure: {e} | RAW: {txt}"
        }

# --- EVALUATION ---
def evaluate(df: pd.DataFrame, version: int = 1):
    results = []

    for _, row in df.iterrows():
        subject = row.get("subject", "")
        body = row.get("body", "")
        prompt = (PROMPT_V1 if version == 1 else PROMPT_V2).format(
            subject=subject, body=body
        )
        result = call_gemini(prompt)
        results.append(result)

    df_res = pd.DataFrame(results)
    
    # Accuracy if ground truth exists
    if "tag" in df.columns:
        gt = df["tag"].astype(str).str.lower()
        pred = df_res["sentiment"].astype(str).str.lower()
        acc = (gt == pred).mean()
        print(f"Version {version} accuracy: {acc:.2%}")

    print(df_res.head())
    return df_res


# --- MAIN ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df = df.head(5)    # limit while testing
    print(df)
    # Create results directory if it doesn't exist
    os.makedirs("results", exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(args.data))[0]
    
    print("--- Running Prompt V1 ---")
    res_v1 = evaluate(df, version=1)

    print("--- Running Prompt V2 ---")
    res_v2 = evaluate(df, version=2)

    out_v1 = f"results/sentiment-{base_name}-v1.csv"
    out_v2 = f"results/sentiment-{base_name}-v2.csv"

    res_v1.to_csv(out_v1, index=False)
    res_v2.to_csv(out_v2, index=False)

    print(f"Saved results to {out_v1} and {out_v2}")


if __name__ == "__main__":
    main()
