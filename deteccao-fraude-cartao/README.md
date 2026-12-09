# Detecção de Fraude em Cartão de Crédito

Notebook completo, da coleta dos dados à explicação do modelo, para identificar transações fraudulentas numa base real e muito desbalanceada.

**Notebook:** [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb), com todas as saídas, tabelas e curvas salvas.

---

## 1. O problema

A base tem 284.807 transações feitas com cartões europeus em setembro de 2013:

- `Time`: segundos desde a primeira transação;
- `Amount`: valor da transação;
- `Class`: a resposta, 1 para fraude e 0 para normal;
- `V1` a `V28`: componentes de PCA, anonimizados para proteger a privacidade.

| Classe | Transações | Proporção |
|---|---:|---:|
| Normal (0) | 284.315 | 99,83% |
| Fraude (1) | 492 | **0,17%** |

### Por que o desbalanceamento muda a forma de avaliar

Um "modelo" que responde **sempre "normal"** acerta **99,83%** das transações e encontra **0%** das fraudes. A acurácia é dominada pela classe majoritária e não diz nada sobre o que importa. Por isso toda a avaliação é feita **na classe de fraude**:

- **Recall**: das fraudes reais, quantas o modelo encontrou. Uma fraude perdida é dinheiro perdido.
- **Precisão**: dos alertas de fraude, quantos eram fraude de verdade. Um falso alarme vira cartão bloqueado e cliente irritado.
- **F1**: média harmônica entre os dois.
- **PR-AUC** (área sob a curva de precisão e recall): resume o modelo em todos os limiares. É mais honesta que a ROC-AUC aqui. Na ROC, a taxa de falsos positivos é dividida pelas ~57 mil normais do teste, então mil falsos alarmes quase não aparecem. A curva de precisão e recall mostra esse custo diretamente.

## 2. Preparação dos dados

| Etapa | O que foi feito | Por quê |
|---|---|---|
| Leitura | `pd.read_csv` direto do link público | O arquivo tem ~150 MB e passa do limite do GitHub, por isso não está no repositório |
| Duplicatas | 1.081 linhas duplicadas removidas | A mesma transação no treino e no teste inflaria as métricas |
| `Amount_log` | `np.log1p(Amount)` no lugar de `Amount` | O valor é muito assimétrico (mediana 22, máximo 25.691) |
| `Hour` | Hora do dia, derivada de `Time` | A taxa de fraude sobe de madrugada. `Time` (segundos corridos em 2 dias) foi descartado porque não generaliza para datas futuras |
| Divisão | 80/20 com `stratify=y` | Mantém a mesma proporção de fraudes nos dois conjuntos: 378 fraudes no treino, 95 no teste |
| Padronização | `StandardScaler` **dentro de um `Pipeline`** | O scaler aprende média e desvio só com o treino (e com cada dobra da validação cruzada), sem vazar informação do teste |

![Exploração](imagens/01_exploracao.png)

## 3. Comparação entre os modelos

Conjunto de teste: 56.746 transações, das quais **95 são fraude**. Métricas da classe de fraude, limiar padrão 0,5:

| Modelo | Recall | Precisão | F1 | PR-AUC | Fraudes pegas | Falsos alarmes | Acurácia |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regressão Logística (baseline) | 0,589 | 0,848 | 0,696 | 0,696 | 56/95 | 10 | 99,91% |
| Reg. Logística `class_weight='balanced'` | **0,874** | 0,055 | 0,103 | 0,681 | 83/95 | 1.434 | 97,45% |
| Random Forest `class_weight='balanced'` | 0,747 | 0,922 | 0,826 | 0,819 | 71/95 | 6 | 99,95% |
| **XGBoost** (`scale_pos_weight=√(neg/pos)`) | 0,758 | **0,960** | **0,847** | **0,824** | 72/95 | **3** | 99,95% |

**Leitura:**

- Todos passam de 97% de acurácia, inclusive o baseline, que deixa passar 4 em cada 10 fraudes. A acurácia não separa os modelos.
- A Regressão Logística balanceada tem o maior recall, mas gera **17 falsos alarmes para cada fraude** encontrada (precisão de 5,5%). Na prática seria inviável.
- Os modelos de árvore são claramente superiores na curva de precisão e recall (PR-AUC ~0,82 contra ~0,69). O XGBoost pega quase as mesmas fraudes que o Random Forest com metade dos falsos alarmes e treina em 5 s, contra 45 s do Random Forest.

![Curvas ROC e de precisão e recall](imagens/03_roc_pr.png)

![Matrizes de confusão](imagens/02_matrizes_confusao.png)

### Undersampling × oversampling (limiar 0,5)

| Modelo | Estratégia | Recall | Precisão | F1 | PR-AUC | Falsos alarmes |
|---|---|---:|---:|---:|---:|---:|
| Reg. Logística | pesos de classe | 0,874 | 0,055 | 0,103 | 0,681 | 1.434 |
| Reg. Logística | undersampling | 0,874 | 0,050 | 0,094 | 0,574 | 1.584 |
| Reg. Logística | oversampling (SMOTE) | 0,874 | 0,052 | 0,098 | 0,683 | 1.510 |
| XGBoost | pesos de classe | 0,758 | **0,960** | **0,847** | **0,824** | 3 |
| XGBoost | undersampling | **0,863** | 0,057 | 0,107 | 0,688 | 1.354 |
| XGBoost | oversampling (SMOTE) | 0,811 | 0,562 | 0,664 | 0,814 | 60 |

Seguindo a regra de testar, os dados mostraram que:

- Reamostrar **sobe o recall** do XGBoost, mas a um custo muito alto em precisão.
- O **undersampling** treina com só ~760 linhas e descarta informação: tem o pior PR-AUC.
- O **SMOTE** fica no meio-termo.
- Para este problema, **pesos de classe moderados com ajuste de limiar** dão o melhor equilíbrio.

![Reamostragem](imagens/05_reamostragem.png)

## 4. Limiar de decisão e SHAP

### Limiar escolhido: **0,37** (XGBoost)

Em vez de fixar o limiar olhando o teste, ele foi escolhido com as probabilidades **out-of-fold** do treino (`cross_val_predict`, 3 dobras): é o limiar que maximiza o F1. O teste foi usado uma única vez, no fim.

| XGBoost, limiar | Recall | Precisão | F1 | Fraudes pegas | Falsos alarmes |
|---|---:|---:|---:|---:|---:|
| 0,50 (padrão) | 0,758 | 0,960 | 0,847 | 72/95 | 3 |
| **0,37 (validação cruzada)** | **0,779** | **0,937** | **0,851** | **74/95** | **5** |
| 0,30 (sugestão da Expert) | 0,789 | 0,926 | 0,852 | 75/95 | 6 |

Baixar o limiar troca 2 falsos alarmes a mais por 2 fraudes a mais detectadas. No teste, 0,37 e 0,30 ficam praticamente empatados (diferença de 1 fraude em 95). O 0,37 tem a vantagem de ter sido escolhido sem olhar o teste, então é o número que eu levaria para produção. Se o custo de uma fraude perdida for muito maior que o de um falso alarme, a curva abaixo mostra que dá para descer até ~0,1 sem perder muita precisão.

![Métricas por limiar](imagens/04_limiar.png)

Na Regressão Logística baseline, a mudança da Expert (0,5 → 0,3) sobe o recall de 0,589 para 0,642, com precisão de 0,849 para 0,836.

### O que o SHAP mostrou

![SHAP beeswarm](imagens/07_shap_beeswarm.png)

- **`V14` é de longe a variável mais decisiva**: valores muito negativos empurram fortemente para fraude (até +6 em log-odds).
- Na sequência vêm **`V4`** (valores **altos** indicam fraude), **`V12`** e **`V10`** (valores **baixos** indicam fraude) e **`V11`** (altos indicam fraude).
- **`Amount_log`** tem efeito pequeno: valores altos aumentam um pouco o risco, mas o valor sozinho não denuncia fraude.
- A variável criada **`Hour` não entrou entre as 15 mais importantes**. A diferença de taxa por hora vista na exploração já está capturada pelos componentes de PCA.

**Uma fraude detectada, explicada:** a transação 94218 (valor 720,38) recebeu probabilidade de fraude de 0,999. Partindo da média do modelo (−3,0 em log-odds), `V14 = −6,68` sozinho somou **+4,8**, seguido de `V10 = −3,6` (+1,85), `V4 = 6,6` (+1,4), `V17 = −8,8` (+1,25) e `V12 = −5,6` (+1,24).

![SHAP de uma fraude](imagens/08_shap_fraude.png)

**Um falso alarme, explicado:** no limiar 0,37, o XGBoost marcou 5 transações normais do teste como fraude. A mais confiante (transação 120085, valor 109,90, 21h) recebeu 0,999. O SHAP mostra que ela tem **exatamente o perfil das fraudes**: `V14 = −7,1` (+5,0), `V10 = −5,6`, `V17 = −12,1`, `V4` alto e `V12` baixo. Ou é uma transação legítima muito atípica, ou um rótulo que vale revisar. Nenhum limiar separa um caso assim; seria preciso mais informação, como o histórico do cliente.

![SHAP de um falso alarme](imagens/09_shap_falso_alarme.png)

## 5. O que mudei em relação ao que a Expert fez

1. **Separei treino e teste antes de padronizar.** O roteiro padroniza e depois separa. Aqui o `StandardScaler` vive dentro do `Pipeline` desde o primeiro modelo, para que o teste nunca influencie a padronização.
2. **Removi as 1.081 transações duplicadas**, que poderiam cair dos dois lados do split.
3. **Criei `Hour` e descartei `Time`.** O SHAP mostrou que `Hour` contribui pouco, e deixo isso registrado.
4. **Escolhi o limiar por validação cruzada** (0,37) em vez de fixar 0,3, e **levei Random Forest e XGBoost para o `Pipeline` com ajuste de limiar**, como a Expert sugeriu.
5. **Ampliei o `GridSearchCV`** com pesos intermediários para a fraude (`{1: 10}`, `{1: 50}`, além de `None` e `'balanced'`) e registrei precisão, F1 e PR-AUC junto do recall. Escolher **só pelo recall** levou a `class_weight='balanced'`: recall de 0,91 na validação cruzada, mas precisão de 0,057. O peso `{1: 10}` dá recall de 0,82 com precisão de 0,75 e é uma escolha muito mais útil. É a armadilha da acurácia ao contrário.
6. **Comparei undersampling e oversampling (SMOTE)** com pesos de classe, sempre dentro de um `Pipeline` do imbalanced-learn, para reamostrar só o treino.
7. **Usei `scale_pos_weight = √(normais/fraudes)` ≈ 24 no XGBoost** em vez do peso total (~580), que derruba a precisão como aconteceu no undersampling.
8. **Expliquei também um erro**: um falso alarme com SHAP, não só um acerto.

## Como rodar

**No Google Colab:** abra o notebook e execute tudo. Só o `imbalanced-learn` e o `shap` podem precisar de `pip install`.

**Localmente:**

```bash
pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao.ipynb
```

O notebook lê a base deste link (não é preciso baixar nada):
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

A execução completa leva cerca de 5 minutos numa CPU comum. O Random Forest é a etapa mais lenta.

## Estrutura

```
deteccao-fraude-cartao/
├── README.md
├── deteccao_fraude_cartao.ipynb   # notebook com saídas salvas
├── resultados.csv                 # tabela final de métricas (gerada pelo notebook)
├── requirements.txt
├── .gitignore                     # impede o creditcard.csv de entrar no repositório
└── imagens/                       # gráficos gerados pelo notebook
```

## Ferramentas

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP, matplotlib e seaborn.
