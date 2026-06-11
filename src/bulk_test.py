import pandas as pd

from ollama_client import ask_ollama

RQ = "Can large language models help automate systematic literature reviews?"

df = pd.read_csv("data/LitSync_Clean_Dataset_2026-06-07.csv")

valid_rows = df[df["Abstract"].notna()].head(100)

results = []

for i, (_, row) in enumerate(valid_rows.iterrows(), start=1):
    title = row["Title"]
    abstract = str(row["Abstract"])

    prompt = f"""
You are conducting title and abstract screening for a systematic literature review.

Research Question:
{RQ}

Paper Title:
{title}

Paper Abstract:
{abstract}

Evaluate how useful this paper is for answering the research question.

Scoring guide:
0-20 = irrelevant
21-40 = weakly related
41-60 = somewhat relevant
61-80 = relevant
81-100 = highly relevant

Return ONLY the integer score.
"""

    score = ask_ollama(prompt, model="qwen2.5:7b")

    print(f"[{i}/100] {score}")

    results.append({
        "Title": title,
        "Score": score
    })

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    by="Score",
    ascending=False
)

result_df.to_csv(
    "outputs/results.csv",
    index=False
)

print("\nDone.")