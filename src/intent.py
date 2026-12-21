import csv
import json
import os
import time

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = ["direct", "retrieve", "calculate", "clarify"]
TRAIN_PATH = "data/train.jsonl"
TEST_PATH = "data/test.jsonl"
HEAD_PATH = "models/intent_head.pt"
FEATURES_PATH = "models/features.pt"

_tok = None
_llm = None
_head = None


def load_llm():
    global _tok, _llm
    if _llm is None:
        _tok = AutoTokenizer.from_pretrained(NAME)
        _llm = AutoModelForCausalLM.from_pretrained(
            NAME,
            dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            device_map=DEVICE,
            use_kernels=False,
        )
        _llm.requires_grad_(False)
        _llm.eval()
    return _tok, _llm


@torch.no_grad()
def feature(question):
    tok, llm = load_llm()
    x = tok(question, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    hidden = llm.model(**x, use_cache=False).last_hidden_state
    return hidden[0, -1].float().cpu()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode(rows):
    X = torch.stack([feature(r["question"]) for r in rows])
    y = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    return X, y


def get_features(train_rows, test_rows):
    train_q = [r["question"] for r in train_rows]
    test_q = [r["question"] for r in test_rows]
    if os.path.exists(FEATURES_PATH):
        cache = torch.load(FEATURES_PATH)
        if cache["train_q"] == train_q and cache["test_q"] == test_q:
            return cache["X_train"], cache["y_train"], cache["X_test"], cache["y_test"], cache["seconds"]
    start = time.time()
    X_train, y_train = encode(train_rows)
    X_test, y_test = encode(test_rows)
    seconds = time.time() - start
    torch.save(
        {
            "train_q": train_q,
            "test_q": test_q,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "seconds": seconds,
        },
        FEATURES_PATH,
    )
    return X_train, y_train, X_test, y_test, seconds


def train():
    torch.manual_seed(42)
    train_rows = read_jsonl(TRAIN_PATH)
    test_rows = read_jsonl(TEST_PATH)
    X_train, y_train, X_test, y_test, feature_seconds = get_features(train_rows, test_rows)

    _, llm = load_llm()
    assert not any(p.requires_grad for p in llm.parameters())
    hidden_size = llm.config.hidden_size

    head = nn.Linear(hidden_size, 4)
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    start = time.time()
    for epoch in range(10):
        head.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(head(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        losses.append(total / len(y_train))
        print("epoch", epoch + 1, "loss", round(losses[-1], 4))
    train_seconds = time.time() - start

    trainable = sum(p.numel() for p in head.parameters())
    total_params = trainable + sum(p.numel() for p in llm.parameters())
    percent = 100 * trainable / total_params
    print("trainable:", trainable, "percent:", percent)
    print("train seconds:", round(train_seconds, 3), "feature seconds:", round(feature_seconds, 3))

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    torch.save(head.state_dict(), HEAD_PATH)

    head.eval()
    with torch.no_grad():
        pred = head(X_test).argmax(dim=1)
    y_true = y_test.tolist()
    y_pred = pred.tolist()
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    print("accuracy:", accuracy, "macro_f1:", macro_f1)
    print(matrix)

    errors = [
        {"question": r["question"], "true": LABELS[t], "pred": LABELS[p]}
        for r, t, p in zip(test_rows, y_true, y_pred)
        if t != p
    ]
    with open("results/intent_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "trainable_params": trainable,
                "trainable_percent": percent,
                "train_seconds": train_seconds,
                "feature_seconds": feature_seconds,
                "epoch_losses": losses,
                "errors": errors,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open("results/confusion_matrix.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + LABELS)
        for label, row in zip(LABELS, matrix.tolist()):
            writer.writerow([label] + row)


def route(question):
    global _head
    if _head is None:
        _, llm = load_llm()
        _head = nn.Linear(llm.config.hidden_size, 4)
        _head.load_state_dict(torch.load(HEAD_PATH))
        _head.eval()
    with torch.no_grad():
        return LABELS[_head(feature(question)).argmax().item()]


if __name__ == "__main__":
    train()