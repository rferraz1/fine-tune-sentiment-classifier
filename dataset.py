# Small, hand-written dataset (not from any benchmark), short Portuguese product/service reviews.
# The reviews are kept in Portuguese on purpose: the point of the project is fine-tuning a
# multilingual model on a real Portuguese-language classification task.
# label: 1 = positive, 0 = negative

TRAIN = [
    ("Produto excelente, superou minhas expectativas.", 1),
    ("Chegou rapido e funciona perfeitamente.", 1),
    ("Atendimento otimo, resolveram meu problema na hora.", 1),
    ("Qualidade impecavel, recomendo muito.", 1),
    ("Adorei o acabamento e a durabilidade.", 1),
    ("Superou o que eu esperava pelo preco.", 1),
    ("Entrega rapida e produto bem embalado.", 1),
    ("Muito satisfeito com a compra.", 1),
    ("Funciona muito bem, sem nenhum defeito.", 1),
    ("Vale cada centavo, comprarei de novo.", 1),
    ("Equipe muito atenciosa e prestativa.", 1),
    ("Melhor compra que fiz esse ano.", 1),
    ("Produto quebrou no primeiro uso.", 0),
    ("Atendimento pessimo, ninguem resolveu meu caso.", 0),
    ("Chegou com defeito e atrasado.", 0),
    ("Nao funciona como anunciado.", 0),
    ("Qualidade muito abaixo do esperado.", 0),
    ("Me arrependi dessa compra.", 0),
    ("Suporte demorou semanas pra responder.", 0),
    ("Material fraco, ja esta desmanchando.", 0),
    ("Propaganda enganosa, produto nao e o mesmo da foto.", 0),
    ("Pessimo custo beneficio.", 0),
    ("Veio faltando peça na caixa.", 0),
    ("Nunca mais compro dessa marca.", 0),
]

TEST = [
    ("Fiquei muito feliz com o resultado.", 1),
    ("Recomendo de olhos fechados.", 1),
    ("Entrega no prazo e produto perfeito.", 1),
    ("Nao chegou e o suporte some.", 0),
    ("Decepcionante, esperava mais.", 0),
    ("Quebrou em uma semana de uso.", 0),
]
