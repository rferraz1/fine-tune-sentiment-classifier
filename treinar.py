#!/usr/bin/env python3
"""
Fine-tuning de um classificador de sentimento (positivo/negativo) em portugues,
partindo de um modelo BERT multilingual pre-treinado.

Loop de treino escrito na mao com PyTorch puro (sem Trainer da HF), pra deixar
explicito o que acontece em cada passo: tokenizar, forward, loss, backward, step.
"""
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TREINO, TESTE

MODELO_BASE = "distilbert-base-multilingual-cased"
EPOCAS = 10
BATCH_SIZE = 4
LR = 5e-5


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SentimentoDataset(Dataset):
    def __init__(self, exemplos, tokenizer):
        self.exemplos = exemplos
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.exemplos)

    def __getitem__(self, idx):
        texto, label = self.exemplos[idx]
        enc = self.tokenizer(texto, truncation=True, padding="max_length", max_length=32, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label)
        return item


def avaliar(modelo, dataloader, device):
    modelo.eval()
    corretos, total = 0, 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            saida = modelo(**batch)
            preds = saida.logits.argmax(dim=-1)
            corretos += (preds == batch["labels"]).sum().item()
            total += len(preds)
    return corretos / total


def main():
    device = get_device()
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    modelo = AutoModelForSequenceClassification.from_pretrained(MODELO_BASE, num_labels=2).to(device)

    treino_ds = SentimentoDataset(TREINO, tokenizer)
    teste_ds = SentimentoDataset(TESTE, tokenizer)
    treino_loader = DataLoader(treino_ds, batch_size=BATCH_SIZE, shuffle=True)
    teste_loader = DataLoader(teste_ds, batch_size=BATCH_SIZE)

    acc_antes = avaliar(modelo, teste_loader, device)
    print(f"\nAcuracia ANTES do fine-tuning (modelo base, pesos aleatorios na cabeca de classificacao): {acc_antes:.2%}")

    otimizador = AdamW(modelo.parameters(), lr=LR)

    modelo.train()
    for epoca in range(1, EPOCAS + 1):
        loss_total = 0.0
        for batch in treino_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            otimizador.zero_grad()
            saida = modelo(**batch)
            saida.loss.backward()
            otimizador.step()
            loss_total += saida.loss.item()
        loss_medio = loss_total / len(treino_loader)
        print(f"Epoca {epoca}/{EPOCAS} - loss medio: {loss_medio:.4f}")

    acc_depois = avaliar(modelo, teste_loader, device)
    print(f"\nAcuracia DEPOIS do fine-tuning: {acc_depois:.2%}")
    print(f"Melhora: {(acc_depois - acc_antes) * 100:+.1f} pontos percentuais")

    frases_novas = [
        "Servico incrivel, super recomendo.",
        "Uma decepcao total, nao funciona.",
    ]
    modelo.eval()
    print("\nTeste com frases novas (nunca vistas no treino):")
    for frase in frases_novas:
        enc = tokenizer(frase, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            pred = modelo(**enc).logits.argmax(dim=-1).item()
        rotulo = "positivo" if pred == 1 else "negativo"
        print(f"  '{frase}' -> {rotulo}")


if __name__ == "__main__":
    main()
