# embedding-drift

Find out when the questions people ask your RAG app or agent have moved away
from what it was built and tested for.

Retrieval quality often drops quietly: users start asking about a new product,
a new policy or a new language, and your index, prompts and evals were tuned on
last month's traffic. `embedding-drift` compares two sets of embeddings
(baseline vs current) and tells you:

- **centroid distance**: `1 - cosine` between the two mean vectors (fast, rough)
- **MMD²**: Maximum Mean Discrepancy with an RBF kernel, unbiased estimate,
  median-distance bandwidth. It sees changes in *shape*, not only in the mean
  (for example one topic replaced by another)
- **p-value**: a seeded permutation test for MMD², so "drift" means more than noise
- **novel items**: current items whose best cosine to *any* baseline item is
  under a threshold, listed with their text, so you can read what is new
- an **exit code** for cron or CI (`--fail-on-drift`)

Pure Python 3.9+, no dependencies. Works with vectors from any embedding model
(OpenAI, Bedrock Titan, Cohere, sentence-transformers ...), as long as both
files use the same model.

## Install

```bash
git clone https://github.com/Sriruthuhasa/embedding-drift
cd embedding-drift
pip install -e .
```

## Input

JSONL, one item per line. `text` is optional and only used in the report:

```json
{"id": "q-1042", "vector": [0.013, -0.27, ...], "text": "how do I reset 2FA?"}
```

## Try it

```bash
python examples/make_example.py          # writes small synthetic 8-dim files
embedding-drift examples/baseline.jsonl examples/same.jsonl
embedding-drift examples/baseline.jsonl examples/drifted.jsonl --top 3 --fail-on-drift
```

Same topics as the baseline:

```text
baseline: 80 vectors, current: 60 vectors
centroid distance : 0.0109  (1 - cosine of the means)
MMD^2 (RBF)       : -0.00437  (bandwidth 1.0372)
permutation p     : 0.6617  -> no drift at alpha=0.05
novel items       : 0.0% of current have best cosine to baseline under the threshold
```

Half of the traffic is a new "account security" topic (exit code 1):

```text
baseline: 80 vectors, current: 60 vectors
centroid distance : 0.4955  (1 - cosine of the means)
MMD^2 (RBF)       : 0.16052  (bandwidth 1.2613)
permutation p     : 0.0050  -> DRIFT at alpha=0.05
novel items       : 21.7% of current have best cosine to baseline under the threshold
most novel:
  +0.157  security-216  security question 216
  +0.227  security-226  security question 226
  +0.280  security-225  security question 225
```

(The unbiased MMD² estimate can be slightly below zero when there is no drift.
That is expected.)

## Options

| option | default | meaning |
|---|---|---|
| `--permutations` | 200 | permutations for the p-value |
| `--alpha` | 0.05 | p-value under this = drift |
| `--novel-threshold` | 0.5 | best cosine under this = novel item (tune per model) |
| `--max-items` | 300 | random subsample per side for the MMD test (it is O(n²)); novelty always uses every item |
| `--top` | 10 | novel items to list |
| `--seed` | 0 | makes subsampling and the p-value repeatable |
| `--json` | off | machine-readable output |
| `--fail-on-drift` | off | exit 1 when drift is found |

## Python

```python
from embedding_drift import Item, compare, format_report

baseline = [Item(id=q.id, vector=q.embedding, text=q.text) for q in last_month]
current = [Item(id=q.id, vector=q.embedding, text=q.text) for q in this_week]

report = compare(baseline, current, novel_threshold=0.55)
print(format_report(report))
if report.drifted:
    ...  # alert, add the novel questions to your eval set, re-index new docs
```

## Ideas for use

- nightly job on yesterday's user queries vs the queries in your eval set
- compare the embeddings of newly ingested documents vs the existing index
- after switching embedding models, check that re-embedded data still matches

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT
