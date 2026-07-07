# Previsão de Score de Crédito com Machine Learning

Projeto de classificação que prevê o score de crédito de clientes de um banco
(**Ruim**, **Ok** ou **Bom**) a partir de dados cadastrais e comportamento
financeiro, comparando três algoritmos de Machine Learning diferentes.

## O problema

Um banco precisa classificar automaticamente o score de crédito de seus
clientes para apoiar decisões de concessão de crédito. Fazer isso manualmente
não escala para uma base de 100 mil clientes — este projeto automatiza essa
classificação com Machine Learning.

## Principais resultados

| Modelo | Acurácia (teste) | Acurácia média (validação cruzada, 5-fold) |
|---|---|---|
| **Random Forest** | **83.3%** | **81.9%** (± 0.32%) |
| Hist Gradient Boosting | 75.9% | 75.3% (± 0.27%) |
| KNN | 75.5% | 73.9% (± 0.23%) |

O **Random Forest** foi o modelo escolhido — melhor acurácia e menor variação
entre os folds de validação cruzada, indicando maior estabilidade.

### Distribuição das classes

![Distribuição do score de crédito](./assets/distribuicao_score.png)

A base é desbalanceada (53% "Standard", 29% "Poor", 18% "Good"). Por isso a
avaliação usa precision/recall/f1 por classe (via `classification_report`),
não apenas acurácia — um modelo que sempre prevê a classe majoritária já
acertaria ~53% sem aprender nada de fato.

### O que mais influencia o score de crédito

![Importância das variáveis](./assets/importancia_variaveis.png)

Dívida total e taxa de uso de crédito são, de longe, as variáveis mais
relevantes na decisão do modelo — resultado que faz sentido do ponto de vista
de negócio e ajuda a validar que o modelo aprendeu um padrão real, não ruído.

### Matriz de confusão (Random Forest)

![Matriz de confusão](./assets/matriz_confusao.png)

## O que foi melhorado em relação à versão original (curso)

Este projeto partiu de um exercício de curso e foi reestruturado com foco em
práticas profissionais de ciência de dados:

- **Análise exploratória adicionada** — a versão original pulava direto para
  o treinamento, sem entender a distribuição da variável-alvo ou correlações.
- **Reprodutibilidade** — `random_state` fixo e `stratify=y` no split de
  treino/teste (a versão original não tinha nenhum dos dois).
- **Normalização para o KNN** — o KNN é um algoritmo baseado em distância;
  sem normalizar as variáveis, colunas com escalas maiores (ex: salário)
  dominam o cálculo sobre colunas menores (ex: idade), distorcendo o
  resultado. A versão original não normalizava.
- **Validação cruzada (5-fold)**, além do split único — resultado mais
  confiável do que depender de uma única divisão de dados.
- **Métricas além de acurácia** — `classification_report` e matriz de
  confusão, essenciais numa base desbalanceada.
- **Terceiro modelo adicionado** (Hist Gradient Boosting) para ampliar a
  comparação além dos dois algoritmos originais.
- **Interpretabilidade** — gráfico de importância de variáveis.
- **Persistência do modelo** com `joblib`, permitindo reutilizar sem
  retreinar.

## Estrutura do projeto

```
analise-credito-ml/
├── README.md
├── requirements.txt
├── notebooks/
│   └── modelo_score_credito.ipynb
├── dados/
│   ├── clientes.csv          # base de treino (100k registros)
│   └── novos_clientes.csv    # clientes para prever
├── modelos/                   # gerado ao rodar o notebook (não versionado)
└── assets/                    # gráficos gerados pelo notebook
```

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook notebooks/modelo_score_credito.ipynb
```

Execute todas as células (`Run All`). O notebook treina os três modelos,
gera os gráficos em `assets/`, salva o modelo escolhido em `modelos/`, e
aplica a previsão nos clientes de `dados/novos_clientes.csv`.

> O modelo treinado (`modelos/*.pkl`) não é versionado no repositório — é um
> artefato gerado a partir do código, não código-fonte. Rodar o notebook
> completo leva cerca de 2 minutos.

## Tecnologias

- Python
- pandas, scikit-learn
- matplotlib, seaborn
- Jupyter Notebook

## Autor

Pedro Henrique Caputo — [LinkedIn](https://linkedin.com/in/pedro-caputo)
