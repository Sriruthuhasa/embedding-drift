"""Write small synthetic example files (8-dim vectors) so the CLI can be tried
without an embedding API.

baseline.jsonl  : "billing" and "shipping" questions (two clusters)
same.jsonl      : new questions from the same two topics
drifted.jsonl   : half billing questions, half a new "account security" topic
"""

import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
TOPICS = {
    "billing": [1, 0.8, 0, 0, 0.1, 0, 0, 0],
    "shipping": [0, 0.1, 1, 0.9, 0, 0, 0, 0],
    "security": [0, 0, 0, 0.1, 0, 0, 1, 0.9],
}


def sample(rng, topic, i, noise=0.25):
    v = [x + rng.gauss(0, noise) for x in TOPICS[topic]]
    return {"id": f"{topic}-{i}", "vector": [round(x, 4) for x in v], "text": f"{topic} question {i}"}


def write(name, rows):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    rng = random.Random(7)
    write("baseline.jsonl", [sample(rng, t, i) for t in ("billing", "shipping") for i in range(40)])
    write("same.jsonl", [sample(rng, t, 100 + i) for t in ("billing", "shipping") for i in range(30)])
    write("drifted.jsonl", [sample(rng, t, 200 + i) for t in ("billing", "security") for i in range(30)])
    print("wrote baseline.jsonl, same.jsonl, drifted.jsonl")
