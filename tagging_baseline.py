import argparse
import pandas as pd
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


def load_df(path):
    df = pd.read_csv(path)
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna(""))
    return df


def embed(model, texts):
    return model.encode(list(texts), normalize_embeddings=True)


def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    args = parser.parse_args()

    train_df = load_df(args.train)
    test_df = load_df(args.test)

    print("Train size:", len(train_df))
    print("Test size:", len(test_df))

    # Create results directory
    out_dir = "results/tagging_hybrid"
    os.makedirs(out_dir, exist_ok=True)

    # Allowed tags per customer (from training)
    tag_sets = {cust: set(g["tag"]) for cust, g in train_df.groupby("customer_id")}

    # Embedding model
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # ---------------------- TRAIN ----------------------
    X_train = embed(embedder, train_df["text"])
    y_train = train_df["tag"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_enc)

    # Precompute tag embeddings
    tag_embeds = {tag: embedder.encode([tag])[0] for tag in sorted(set(y_train))}

    # ---------------------- TEST ----------------------
    preds = []
    sims = []

    for _, row in test_df.iterrows():
        vec = embedder.encode([row["text"]])[0]

        cls_pred_enc = clf.predict([vec])[0]
        cls_pred = le.inverse_transform([cls_pred_enc])[0]

        allowed = tag_sets.get(row["customer_id"], set())

        # fallback to similarity if classifier predicts unseen tag
        if cls_pred not in allowed:
            best = None
            best_sim = -1

            for tag in allowed:
                sim = cosine(vec, tag_embeds[tag])
                if sim > best_sim:
                    best_sim = sim
                    best = tag

            cls_pred = best if best is not None else "UNKNOWN"

        preds.append(cls_pred)

    # ---------------------- METRICS ----------------------
    acc = accuracy_score(test_df["tag"], preds)
    report = classification_report(test_df["tag"], preds, zero_division=0)

    print(f"\n🔥 FINAL HYBRID ACCURACY: {acc:.4f}\n")
    print(report)

    # ---------------------- SAVE RESULTS ----------------------
    result_df = pd.DataFrame({
        "true": test_df["tag"],
        "pred": preds,
        "text": test_df["text"]
    })

    result_df.to_csv(f"{out_dir}/predictions.csv", index=False)

    with open(f"{out_dir}/summary.txt", "w") as f:
        f.write(f"Final Hybrid Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print(f"\n📁 Saved predictions → {out_dir}/predictions.csv")
    print(f"📁 Saved summary → {out_dir}/summary.txt\n")


if __name__ == "__main__":
    main()
