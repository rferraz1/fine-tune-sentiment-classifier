🇺🇸 [Read in English](README.md)

# fine-tune-sentiment-classifier

Fine-tuning real de um modelo BERT multilingual pré-treinado (`distilbert-base-multilingual-cased`) pra classificar sentimento (positivo/negativo) em reviews curtos em português. Loop de treino escrito em PyTorch puro (sem `Trainer` da Hugging Face), pra deixar explícito cada passo: tokenizar → forward → loss → backward → atualizar pesos.

## Por que esse projeto existe

Diferente de usar um modelo pronto via API (como faço nos projetos de RAG e agentes), aqui o objetivo é ajustar os **pesos internos** de um modelo pré-treinado pro meu problema específico — o processo de fine-tuning em si, não só consumir um modelo já treinado.

## Dataset

24 frases de treino e 6 de teste, escritas à mão (reviews curtos tipo "produto/atendimento"), balanceadas entre positivo e negativo. Pequeno de propósito — ver seção de limitações. As frases ficam em português de propósito: é justamente um classificador pra português.

## Resultado real (última execução)

```
Acurácia ANTES do fine-tuning (cabeça de classificação com pesos aleatórios): 50.00%

Época 1/10 - loss médio: 0.7008
Época 5/10 - loss médio: 0.0371
Época 10/10 - loss médio: 0.0025

Acurácia DEPOIS do fine-tuning: 66.67%
Melhora: +16.7 pontos percentuais

Teste com frases novas (nunca vistas no treino):
  'Serviço incrível, super recomendo.' -> positivo
  'Uma decepção total, não funciona.' -> negativo
```

## Aprendizado honesto (não só o resultado bonito)

Numa primeira rodada com menos épocas (4) e learning rate menor, a acurácia no teste **piorou** em vez de melhorar — o loss ainda estava caindo devagar e o modelo não tinha convergido. Aumentar pra 10 épocas resolveu, mas o loss indo a quase zero (0.0025) enquanto o conjunto de teste tem só 6 exemplos é sinal claro de **overfitting**: o modelo decorou o treino, não necessariamente generalizou. Com um dataset desse tamanho isso é esperado — o ponto do projeto era passar pelo processo real de fine-tuning, incluindo esse tipo de resultado imperfeito, e não simular um resultado perfeito artificialmente.

## Uso

```bash
pip install torch transformers
python3 train.py
```

Roda em MPS (GPU do Apple Silicon) automaticamente se disponível, senão cai pra CPU.

## Limitações

- Dataset minúsculo (30 frases no total) — só serve pra demonstrar o pipeline de fine-tuning, não pra um classificador de produção. Um dataset real teria centenas/milhares de exemplos.
- Sem validação cruzada nem early stopping — o modelo treina por um número fixo de épocas, o que favorece overfitting num dataset pequeno.
- Pesos do modelo fine-tunado não são salvos neste repo (evitar subir binário grande pro git) — o script recria o treino do zero a cada execução.
