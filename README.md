# Ocupação Inteligente — Indústria 4.0

Pipeline de Ciência de Dados e Machine Learning que identifica a ocupação de salas a partir de sensores ambientais IoT, aplicado à automação predial e à eficiência energética.

> **Status:** as sete fases estão implementadas e publicadas na branch `develop`. O notebook único executado e o merge na `main` são as etapas finais de entrega; até lá, a `main` contém apenas a estrutura inicial.

| Item | Informação |
|---|---|
| Projeto | Projeto de Integração de Dados com IA |
| Autor | Petras Ruben Carvalho |
| Curso | SCTEC Aperfeiçoar — Integração de IA com Dados |
| Instituição | SENAI / SCTEC |
| Professor | Felipe Rodrigues Souza |
| Entrega | AVA, até 30/11/2026 às 22h |

## 1. Objetivo

Um complexo industrial precisa saber se salas técnicas e escritórios estão ocupados, para automatizar o desligamento de iluminação e climatização. O projeto compara dois classificadores — **KNN** e **Árvore de Decisão** — na previsão de `Occupancy` (0 = desocupado, 1 = ocupado) a partir de sensores ambientais, com a acurácia como métrica principal.

O trabalho é experimental: mostra se a classificação é viável para apoiar a automação, mas não há integração com equipamentos, implantação nem medição de economia de energia.

```mermaid
flowchart LR
    A[Sensores IoT<br>UCI] --> B[ETL] --> C[EDA] --> D[Data Prep] --> E[Feature<br>Engineering]
    E --> F[Divisão<br>80/20] --> G[StandardScaler<br>só KNN] --> H[Hiperparâmetros] --> I[Avaliação<br>e veredito]
```

## 2. Dataset

**Occupancy Detection** — Luis Candanedo (2016), UCI Machine Learning Repository. DOI [10.24432/C5X01N](https://doi.org/10.24432/C5X01N). Licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Arquivo | Registros | Período (2015) | Uso |
|---|---:|---|---|
| `datatest.txt` | 2.665 | 02/02 a 04/02 | Base principal |
| `datatest2.txt` | 9.752 | 11/02 a 18/02 | Base principal |
| `datatraining.txt` | 8.143 | 04/02 a 10/02 | Somente avaliação complementar |

Atributos: `Temperature` (°C), `Humidity` (%), `Light` (lux), `CO2` (ppm), `HumidityRatio` (kg/kg), `date` e o alvo `Occupancy`. A base principal tem 12.417 registros (24,33% ocupados). Origem, licença, hashes, camadas de dados e regra de precisão decimal: [dados/README.md](dados/README.md).

## 3. Tecnologias

Python 3.14.4, pandas 3.0.2, NumPy 2.4.4, Matplotlib 3.10.9, Seaborn 0.13.2, scikit-learn 1.8.0, SciPy 1.18.1 e ipykernel 7.2.0, fixados em [`requirements.txt`](requirements.txt). Desenvolvimento no VS Code com células `# %%` (executáveis como notebook Jupyter), versionamento com Git e GitHub.

## 4. Estrutura do repositório

```text
ocupacao_inteligente_industria_4_0/
├── ocupacao_inteligente.py            # versão acadêmica (fonte do notebook de entrega)
├── requirements.txt
├── dados/
│   ├── README.md                      # origem, licença, camadas e hashes
│   ├── brutos/                        # pacote original da UCI (sem alterações)
│   ├── consolidados/                  # occupancy.csv — precisão original
│   ├── tratados/                      # occupancy_tratado.csv — precisão padronizada
│   └── features/                      # occupancy_features.csv — com CO2_Light_Ratio
├── resultados/
│   ├── graficos/academico/            # gráficos da versão acadêmica
│   ├── modelagem/academico/           # tabelas e previsões da versão acadêmica
│   ├── graficos/, modelagem/          # evidências da versão completa
│   └── referencia_historica/          # resultados anteriores à regra decimal
└── analises_complementares/
    ├── ocupacao_inteligente_completo.py   # versão completa, com auditorias e análises avançadas
    └── README.md
```

## 5. Versão acadêmica e versão completa

| Versão | Arquivo | Finalidade | Produz |
|---|---|---|---|
| **Acadêmica** | `ocupacao_inteligente.py` | Atender ao enunciado de forma direta e didática; origem do notebook de entrega | As três bases de dados, 8 gráficos e 5 CSVs em `resultados/*/academico/` |
| Completa | `analises_complementares/ocupacao_inteligente_completo.py` | Preservar as auditorias, a dependência temporal detalhada, a comparação de atributos, o McNemar (exploratório) e a comparação histórica | As mesmas bases, 16 gráficos e 10 CSVs em `resultados/graficos/` e `resultados/modelagem/` |

As duas versões produzem os mesmos dados, índices, folds, hiperparâmetros, previsões e métricas principais. A versão acadêmica é independente: não lê nada produzido pela versão completa. Detalhes em [analises_complementares/README.md](analises_complementares/README.md).

## 6. Metodologia

| Fase | O que é feito |
|---|---|
| ETL | Download condicional da UCI, leitura e consolidação de `datatest.txt` e `datatest2.txt` |
| 01 — EDA | Dimensões, `info()`, `describe()`, avaliação de `date`, histogramas, classes e correlação de Pearson |
| 02 — Data Prep | Regra de casas decimais, duplicidades, ausentes, imputação apenas simulada (média × mediana), boxplots e IQR |
| 03 — Feature Engineering | `CO2_Light_Ratio = CO2 / (Light + 1)`, com verificação de ausentes antes do cálculo |
| 04 — Divisão | Seis atributos (`date` fora de `X`); treino 80% (9.933) e teste 20% (2.484), `stratify=y`, `random_state=42`, antes de qualquer escalonamento |
| 05 — StandardScaler | `fit_transform` só no treino e `transform` no teste, apenas para o KNN; Árvore sem escala |
| 06 — Hiperparâmetros | K ∈ {3, 5, 7, 9, 11} e `max_depth` ∈ {3, 5, 10, None}; seleção por validação cruzada estratificada (5 folds) no treino; acurácia de treino e teste; validação temporal complementar |
| 07 — Avaliação | Baseline `DummyClassifier`, matrizes de confusão, acurácia, precision, recall, F1, balanced accuracy e avaliação complementar no `datatraining.txt` |

Princípios: nenhum registro removido, dados brutos preservados, transformações que aprendem com os dados ajustadas só no treino e hiperparâmetros escolhidos antes de consultar o teste.

## 7. Principais resultados

**EDA.** Classes desbalanceadas (75,67% desocupados). `Light` é o atributo mais associado à ocupação (correlação de 0,92), seguido de `Temperature` (0,58) e `CO2` (0,37). As escalas dos sensores vão de milésimos a milhares.

![Histogramas](resultados/graficos/academico/eda_01_histogramas.png)
![Classes](resultados/graficos/academico/eda_02_distribuicao_occupancy.png)
![Correlação](resultados/graficos/academico/eda_03_correlacao_pearson.png)

**Data Prep.** Os 12.417 registros foram mantidos: não há duplicatas integrais nem ausentes, e nenhum valor foi imputado na base real. Na simulação, a média foi usada em `Humidity` (quase simétrica) e a mediana em `CO2` (assimétrica à direita). Os potenciais outliers (447 em `Temperature`, 7 em `Light` e 992 em `CO2`) são fisicamente plausíveis e foram mantidos.

![Boxplots](resultados/graficos/academico/dp_01_boxplots.png)

**Feature Engineering.** `CO2_Light_Ratio` é igual a `CO2` quando `Light = 0` e tem redundância parcial com `Light`; não foi demonstrado ganho preditivo consistente.

![Nova variável](resultados/graficos/academico/fe_01_distribuicao_nova_variavel.png)

**Hiperparâmetros** (acurácia):

| Configuração | Treino | Validação cruzada | Teste |
|---|---:|---:|---:|
| **K = 3** | 99,57% | **99,17%** | 99,56% |
| K = 5 | 99,47% | 99,16% | 99,56% |
| K = 7 | 99,33% | 99,13% | 99,07% |
| K = 9 | 99,21% | 99,11% | 99,03% |
| K = 11 | 99,15% | 99,08% | 98,91% |
| `max_depth` = 3 | 99,17% | 99,05% | 98,63% |
| **`max_depth` = 5** | 99,28% | **99,07%** | 99,03% |
| `max_depth` = 10 | 99,66% | 98,99% | 99,11% |
| `max_depth` = None | 100,00% | 98,96% | 99,24% |

K = 3 superou K = 5 por um único registro na validação cruzada. O overfitting é mais claro na Árvore sem limite e com profundidade 10. Na validação temporal (`TimeSeriesSplit(5, gap=60)`), a média cai para 94,62% (KNN) e 87,27% (Árvore), sobretudo em um fim de semana sem ocupação.

![Hiperparâmetros](resultados/graficos/academico/modelagem_01_comparacao_hiperparametros.png)

**Avaliação final:**

| Métrica | Dummy | KNN (K = 3) | Árvore (`max_depth` = 5) |
|---|---:|---:|---:|
| Acurácia no teste (2.484 registros) | 75,68% | **99,56%** | 99,03% |
| Balanced accuracy | 50,00% | 99,54% | 99,14% |
| Precision / recall (ocupado) | indefinida / 0% | 98,69% / 99,50% | 96,77% / 99,34% |
| TN / FP / FN / TP | 1.880 / 0 / 604 / 0 | 1.872 / 8 / 3 / 601 | 1.860 / 20 / 4 / 600 |
| `datatraining.txt` (8.143): acurácia | 78,77% | 95,71% | **98,13%** |
| `datatraining.txt`: FP / FN | 0 / 1.729 | 235 / 114 | 134 / 18 |

![Matrizes de confusão](resultados/graficos/academico/avaliacao_01_matrizes_confusao.png)
![Métricas](resultados/graficos/academico/avaliacao_02_comparacao_metricas.png)

Tabelas e previsões individuais: [`resultados/modelagem/academico/`](resultados/modelagem/academico/).

## 8. Conclusão

**Vencedor acadêmico: KNN com K = 3.** Teve a maior acurácia no teste oficial (99,56% contra 99,03%), menos erros (11 contra 24), a melhor validação cruzada e a melhor média na validação temporal. As margens são pequenas.

**Consideração operacional:** a Árvore com `max_depth` = 5 é candidata alternativa para avaliação supervisionada, pelo melhor resultado no `datatraining.txt` (18 contra 114 falsos negativos) e pelas regras auditáveis, mas foi bem pior no fim de semana da validação temporal.

**Nenhum dos modelos está validado para operação autônoma.** O projeto mostra potencial para automação predial, mas não mede economia de energia: não há estimativas de kWh, custos ou emissões.

## 9. Limitações

- Registros a cada minuto e divisão aleatória: o teste tem vizinhos quase idênticos no treino (96,10% a até 61 s) e tende a ser otimista.
- Uma única sala, em fevereiro de 2015, com um só fim de semana na base principal; o `datatraining.txt` é um período intermediário da mesma coleta, não uma validação externa. Não houve validação independente em ambiente industrial.
- Classes desbalanceadas e forte dependência de `Light`, que sofre interferência da luz natural e seria afetada pelo próprio sistema (retroalimentação: apagar a luz tende a manter a previsão "desocupado").
- `CO2_Light_Ratio` não mostrou ganho preditivo consistente; foi mantida por fazer parte do fluxo exigido.
- O teste foi consultado na Fase 06, por exigência do enunciado.
- A regra de casas decimais foi adotada depois de uma primeira avaliação completa, com teste e `datatraining.txt` já consultados; com a precisão original, a seleção era K = 5 (99,40% no teste), e a Árvore teve as mesmas previsões nas duas versões. A comparação é uma análise de sensibilidade posterior.
- Não há medição de consumo: nenhum resultado indica economia de energia.

Melhorias futuras: dados de outros ambientes e estações, validação em períodos futuros, sensores adicionais (movimento, portas, consumo elétrico) e medição de energia em um piloto supervisionado.

## 10. Instalação e execução

Testado com Python 3.14.4 no Windows (PowerShell). Enquanto a `main` não recebe a versão final, use a branch `develop`:

```powershell
git clone https://github.com/petrascarvalho/ocupacao_inteligente_industria_4_0.git
cd ocupacao_inteligente_industria_4_0
git switch develop
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python ocupacao_inteligente.py
```

No VS Code, também é possível selecionar o interpretador `.venv` e executar as células de [`ocupacao_inteligente.py`](ocupacao_inteligente.py) em ordem. Execute sempre a partir da raiz do repositório, pois os caminhos são relativos. Se faltarem arquivos em `dados/brutos/`, o script baixa o pacote oficial da UCI e extrai apenas os ausentes. A execução leva cerca de 10 segundos.

A versão completa (cerca de 35 segundos) roda com `python analises_complementares/ocupacao_inteligente_completo.py`, também a partir da raiz; como ela regrava os resultados históricos, prefira executá-la em uma cópia do projeto.

## 11. Referências

- Candanedo, L. (2016). *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5X01N>
- Candanedo, L.; Feldheim, V. (2016). Accurate occupancy detection of an office room from light, temperature, humidity and CO2 measurements using statistical learning models. *Energy and Buildings*, 112.
- Documento oficial do Projeto Avaliativo e materiais MUS01 e MUS02 do curso (uso local, não redistribuídos).
- [scikit-learn — documentação](https://scikit-learn.org/stable/); repositórios didáticos [mapa-hard-skills](https://github.com/Desenvolvimento-IA-Analise-Preditiva-T1/mapa-hard-skills) e [scikit-learn-pipeline](https://github.com/Desenvolvimento-IA-Analise-Preditiva-T1/scikit-learn-pipeline).
- Histórico de desenvolvimento: branches `feature/*` e pull requests #1 a #12 do repositório; a versão anterior à regra decimal está no commit `c677cf69ac212cbf2ee2a55ba2d86f8b2532530a`.
