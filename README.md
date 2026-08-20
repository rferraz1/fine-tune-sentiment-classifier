🇧🇷 [Leia em português](README.pt-BR.md)

# fine-tune-sentiment-classifier

Real fine-tuning of a pretrained multilingual BERT model (`distilbert-base-multilingual-cased`) to classify sentiment (positive/negative) in short Portuguese reviews. Training loop written in pure PyTorch (no Hugging Face `Trainer`), to make each step explicit: tokenize → forward → loss → backward → update weights.

## Why this project exists

Unlike using an off-the-shelf model via API (as I do in the RAG and agent projects), the goal here is to adjust the **internal weights** of a pretrained model for my specific problem — the fine-tuning process itself, not just consuming an already-trained model.

## Dataset

24 training sentences and 6 test sentences, hand-written (short "product/service" reviews), balanced between positive and negative. Small on purpose — see the limitations section. The sentences are kept in Portuguese on purpose: this is specifically a Portuguese-language classifier.

## Real result (last run)

```
Accuracy BEFORE fine-tuning (random-weight classification head): 50.00%

Epoch 1/10 - avg loss: 0.7008
Epoch 5/10 - avg loss: 0.0371
Epoch 10/10 - avg loss: 0.0025

Accuracy AFTER fine-tuning: 66.67%
Improvement: +16.7 percentage points

Testing on new sentences (never seen during training):
  'Serviço incrível, super recomendo.' -> positive
  'Uma decepção total, não funciona.' -> negative
```

## Honest takeaway (not just the pretty result)

In an earlier run with fewer epochs (4) and a smaller learning rate, test accuracy actually **got worse** instead of improving — loss was still dropping slowly and the model hadn't converged. Bumping it to 10 epochs fixed that, but loss going to near-zero (0.0025) while the test set has only 6 examples is a clear sign of **overfitting**: the model memorized the training set, not necessarily generalized. With a dataset this size that's expected — the point of the project was going through the real fine-tuning process, including this kind of imperfect result, rather than artificially simulating a perfect one.

## Usage

```bash
pip install torch transformers
python3 train.py
```

Runs on MPS (Apple Silicon GPU) automatically if available, otherwise falls back to CPU.

## Limitations

- Tiny dataset (30 sentences total) — only good for demonstrating the fine-tuning pipeline, not a production classifier. A real dataset would have hundreds/thousands of examples.
- No cross-validation or early stopping — the model trains for a fixed number of epochs, which favors overfitting on a small dataset.
- The fine-tuned model weights aren't saved in this repo (to avoid pushing a large binary to git) — the script recreates the training run from scratch every time.
