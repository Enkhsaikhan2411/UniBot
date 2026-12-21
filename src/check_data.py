import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(text):
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


train = read("data/train.jsonl")
test = read("data/test.jsonl")
ok = True

for name, rows, per_class in (("train", train, 20), ("test", test, 5)):
    counts = Counter(r["label"] for r in rows)
    print(name, len(rows), dict(sorted(counts.items())))
    if len(rows) != per_class * 4 or any(counts.get(k, 0) != per_class for k in range(4)):
        ok = False
        print(name, "WRONG COUNTS")
    normalized = [norm(r["question"]) for r in rows]
    inner = len(normalized) - len(set(normalized))
    print(name, "duplicates inside:", inner)
    if inner:
        ok = False

train_set = {norm(r["question"]) for r in train}
exact = [r["question"] for r in test if norm(r["question"]) in train_set]
print("exact overlap:", len(exact))
if exact:
    ok = False

near = []
for t in test:
    for r in train:
        score = SequenceMatcher(None, norm(t["question"]), norm(r["question"])).ratio()
        if score >= 0.8:
            near.append((round(score, 2), t["question"], r["question"]))
print("near duplicates (>=0.8):", len(near))
for item in near:
    print(item)

print("OK" if ok else "FAILED")
sys.exit(0 if ok else 1)