# rag_system.py
"""Part C – Mini‑RAG for Knowledge‑Base Answering

This script builds a tiny Retrieval‑Augmented Generation (RAG) pipeline using
* sentence‑transformers for embeddings (open‑source, no API key needed)
* cosine similarity for retrieval
* Gemini API (google‑generativeai) for the generation step.

It expects a folder of plain‑text KB articles (e.g. `data/kb_articles/`).
Two example queries are run at the end of the script.
"""

import os
import argparse
import json
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

# ------------------------------------------------------------
# Configuration & Helper Functions
# ------------------------------------------------------------

def load_kb_articles(kb_dir: str):
    """Load all .txt files from the KB directory.
    Returns a list of dicts with keys: `path`, `title`, `content`.
    """
    articles = []
    for file_path in glob.glob(os.path.join(kb_dir, "*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        title = Path(file_path).stem
        articles.append({"path": file_path, "title": title, "content": content})
    return articles

def embed_articles(articles, model):
    """Compute embeddings for each article's content.
    Returns a NumPy matrix of shape (n_articles, dim).
    """
    texts = [a["content"] for a in articles]
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.array(embeddings)

def retrieve(query, articles, article_embeds, model, top_k=3):
    """Retrieve the top_k most similar articles for a query.
    Returns a list of article dicts.
    """
    query_emb = model.encode([query], normalize_embeddings=True)
    # Cosine similarity is dot product because vectors are normalized
    sims = np.dot(article_embeds, query_emb.T).squeeze()
    top_idx = np.argsort(sims)[::-1][:top_k]
    retrieved = [articles[i] for i in top_idx]
    return retrieved, sims[top_idx]

def build_prompt(query, retrieved):
    """Create a prompt that includes the query and the retrieved snippets.
    The LLM is asked to answer and also return a confidence score.
    """
    snippets = "\n\n---\n\n".join([f"Title: {a['title']}\nContent: {a['content']}" for a in retrieved])
    prompt = f"""
You are an assistant that answers user questions using the provided knowledge‑base snippets.
Return a JSON object with two keys:
  - "answer": a concise answer to the user's query.
  - "confidence": a float between 0 and 1 indicating how confident you are based on the relevance of the snippets.
Only output the JSON, no extra text.

User query: {query}

Relevant snippets (most relevant first):
{snippets}
"""
    return prompt.strip()

def call_gemini(prompt, model):
    response = model.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(temperature=0.2)
    )
    
    # Try extracting from candidates field
    try:
        txt = response.candidates[0].content.parts[0].text.strip()
    except Exception:
        txt = response.text.strip() if hasattr(response, "text") else ""

    # ✨ REMOVE markdown code fences
    if txt.startswith("```"):
        txt = txt.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(txt)
    except Exception as e:
        data = {
            "answer": "[Parse error]",
            "confidence": 0.0,
            "error": f"{e} | RAW: {txt}"
        }

    return data

# ------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Mini RAG using Gemini and sentence‑transformers")
    parser.add_argument("--kb", required=True, help="Path to folder with .txt KB articles")
    args = parser.parse_args()

    # Load environment (Gemini API key)
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env file")
    genai.configure(api_key=api_key)
    llm = genai.GenerativeModel("gemini-2.0-flash")

    # Load and embed KB
    articles = load_kb_articles(args.kb)
    if not articles:
        raise RuntimeError(f"No .txt files found in {args.kb}")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    article_embeds = embed_articles(articles, embedder)

    # Example queries
    queries = [
        "How do I configure automations in Hiver?",
        "Why is CSAT not appearing?"
    ]

    results = []
    for q in queries:
        retrieved, sims = retrieve(q, articles, article_embeds, embedder, top_k=3)
        print(f"\n=== Query: {q}\n")
        print("Retrieved articles:")
        for a, sim in zip(retrieved, sims):
            print(f"- {a['title']} (score: {sim:.3f})")
        prompt = build_prompt(q, retrieved)
        result = call_gemini(prompt, llm)
        print("\nGenerated answer:")
        print(result.get("answer", "[No answer]"))
        print(f"Confidence: {result.get('confidence', 0.0):.2f}\n")
        
        # Append result for saving
        results.append({
            "query": q,
            "retrieved": [a['title'] for a in retrieved],
            "answer": result.get("answer", ""),
            "confidence": result.get("confidence", 0.0),
            "error": result.get("error", "")
        })

    # Save results to results/rag-results.json
    os.makedirs("results", exist_ok=True)
    with open("results/rag-results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved RAG results to results/rag-results.json")

if __name__ == "__main__":
    main()
