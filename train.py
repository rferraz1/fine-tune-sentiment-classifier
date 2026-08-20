#!/usr/bin/env python3
"""
Fine-tunes a Portuguese sentiment classifier (positive/negative),
starting from a pretrained multilingual BERT model.

Training loop hand-written in pure PyTorch (no HF Trainer), to make
explicit what happens at each step: tokenize, forward, loss, backward, step.
"""
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TRAIN, TEST

BASE_MODEL = "distilbert-base-multilingual-cased"
EPOCHS = 10
BATCH_SIZE = 4
LR = 5e-5


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SentimentDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text, label = self.examples[idx]
        enc = self.tokenizer(text, truncation=True, padding="max_length", max_length=32, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label)
        return item


def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            output = model(**batch)
            preds = output.logits.argmax(dim=-1)
            correct += (preds == batch["labels"]).sum().item()
            total += len(preds)
    return correct / total


def main():
    device = get_device()
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2).to(device)

    train_ds = SentimentDataset(TRAIN, tokenizer)
    test_ds = SentimentDataset(TEST, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    acc_before = evaluate(model, test_loader, device)
    print(f"\nAccuracy BEFORE fine-tuning (base model, random weights in the classification head): {acc_before:.2%}")

    optimizer = AdamW(model.parameters(), lr=LR)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            total_loss += output.loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{EPOCHS} - avg loss: {avg_loss:.4f}")

    acc_after = evaluate(model, test_loader, device)
    print(f"\nAccuracy AFTER fine-tuning: {acc_after:.2%}")
    print(f"Improvement: {(acc_after - acc_before) * 100:+.1f} percentage points")

    # Kept in Portuguese on purpose — this is a Portuguese-language classifier.
    new_sentences = [
        "Servico incrivel, super recomendo.",
        "Uma decepcao total, nao funciona.",
    ]
    model.eval()
    print("\nTesting on new sentences (never seen during training):")
    for sentence in new_sentences:
        enc = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            pred = model(**enc).logits.argmax(dim=-1).item()
        label = "positive" if pred == 1 else "negative"
        print(f"  '{sentence}' -> {label}")


if __name__ == "__main__":
    main()
