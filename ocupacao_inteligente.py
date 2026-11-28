# %% [markdown]
# # PROJETO DE INTEGRAÇÃO DE DADOS COM IA
# ## Ocupação Inteligente - Indústria 4.0
#
# - **Autor:** Petras Ruben Carvalho.
# - **Professor:** Felipe Rodrigues Souza.
# - **Instituição:** SENAI / SCTEC.
#
# **Objetivo:** prever a ocupação de salas (`Occupancy`) com sensores IoT, comparando KNN e Árvore de Decisão.
#
# **Base:** Occupancy Detection (UCI, CC BY 4.0) — `datatest.txt` + `datatest2.txt` = 12.417 registros.

# %% [markdown]
# ## PREPARAÇÃO INICIAL E ETL
#
# Bibliotecas, configurações, caminhos relativos e download condicional dos dados da UCI.

# %%
# Bibliotecas padrão do Python
import os
import zipfile
import urllib.request

# Análise e manipulação de dados
import pandas as pd
import numpy as np

# Visualização de dados
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.model_selection import train_test_split, StratifiedKFold, TimeSeriesSplit, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, precision_score, recall_score)

# Configurações visuais
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# %%
# Caminhos relativos à raiz do projeto
pasta_brutos = "dados/brutos"
pasta_processados = "dados/processados"
pasta_graficos = "resultados/graficos"
pasta_resultados = "resultados/modelagem"
for pasta in [pasta_brutos, pasta_processados, pasta_graficos, pasta_resultados]:
    os.makedirs(pasta, exist_ok=True)

caminho_zip = f"{pasta_brutos}/occupancy_data.zip"
caminho_csv = f"{pasta_processados}/occupancy.csv"
caminho_tratado = f"{pasta_processados}/occupancy_tratado.csv"
caminho_features = f"{pasta_processados}/occupancy_features.csv"

# Download do ZIP oficial da UCI e extração apenas dos arquivos ausentes
url_uci = "https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip"
arquivos_brutos = ["datatest.txt", "datatest2.txt", "datatraining.txt"]
ausentes = [nome for nome in arquivos_brutos if not os.path.exists(f"{pasta_brutos}/{nome}")]

if ausentes:
    if not os.path.exists(caminho_zip):
        urllib.request.urlretrieve(url_uci, caminho_zip)
    with zipfile.ZipFile(caminho_zip) as arquivo_zip:
        for nome in ausentes:
            arquivo_zip.extract(nome, pasta_brutos)
    print("Arquivos extraídos:", ausentes)
else:
    print("Arquivos brutos já disponíveis.")

# %% [markdown]
# ### Consolidação dos dados
#
# Concatenação dos dois arquivos com índice único. A recarga exata confirma a precisão original.

# %%
df1 = pd.read_csv(f"{pasta_brutos}/datatest.txt")
df2 = pd.read_csv(f"{pasta_brutos}/datatest2.txt")

assert df1.columns.equals(df2.columns), "Os arquivos têm colunas diferentes."
df = pd.concat([df1, df2], ignore_index=True)
assert df.shape == (12417, 7), "Dimensões inesperadas na base consolidada."

df.to_csv(caminho_csv, index=False)
df_consolidado = pd.read_csv(caminho_csv)
pd.testing.assert_frame_equal(df, df_consolidado, check_exact=True)

print("datatest.txt:", df1.shape, "| datatest2.txt:", df2.shape, "| consolidada:", df_consolidado.shape)

# %% [markdown]
# ## FASE 01 - Análise Exploratória de Dados
#
# Objetivo: identificar padrões, distribuições e correlações na base consolidada.

# %%
colunas_sensores = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
unidades = {"Temperature": "°C", "Humidity": "%", "Light": "lux", "CO2": "ppm", "HumidityRatio": "kg/kg"}

print("Dimensões:", df_consolidado.shape)
print("Colunas:", list(df_consolidado.columns))
print(df_consolidado.head())
print()
df_consolidado.info()
print()
print(df_consolidado.describe())

# %% [markdown]
# ### Avaliação da coluna `date`
#
# Conversão temporária para verificar período, ordem e intervalos. `date` não será preditora.

# %%
datas = pd.to_datetime(df_consolidado["date"], format="%Y-%m-%d %H:%M:%S")
intervalos = datas.diff().dropna()

print("Período:", datas.min(), "a", datas.max())
print("Ordem cronológica:", datas.is_monotonic_increasing, "| timestamps únicos:", datas.is_unique)
print("Intervalos mais frequentes (s):", intervalos.dt.total_seconds().value_counts().head(3).to_dict())
print("Maior intervalo:", intervalos.max(), "(fronteira entre os dois arquivos)")

# %% [markdown]
# ### Gráficos da EDA
#
# Histogramas dos sensores, distribuição das classes e correlação de Pearson.

# %%
fig, eixos = plt.subplots(2, 3, figsize=(15, 9))
for eixo, coluna in zip(eixos.flatten(), colunas_sensores):
    sns.histplot(df_consolidado[coluna], bins=30, ax=eixo)
    eixo.set_title(coluna)
    eixo.set_xlabel(unidades[coluna])
    eixo.set_ylabel("Frequência")
eixos.flatten()[-1].set_visible(False)
fig.suptitle("Distribuição das variáveis ambientais")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/eda_01_histogramas.png", dpi=150)
plt.show()

# %%
contagem_classes = df_consolidado["Occupancy"].value_counts().sort_index()
percentual_classes = contagem_classes / contagem_classes.sum() * 100
print(pd.DataFrame({"Registros": contagem_classes, "Percentual (%)": percentual_classes.round(2)}))

fig, eixo = plt.subplots(figsize=(7, 5))
barras = eixo.bar(["0 — Desocupado", "1 — Ocupado"], contagem_classes, color=["#4C72B0", "#DD8452"])
# Rótulos no padrão brasileiro: 9.396 (75,67%)
rotulos = [f"{n:,}".replace(",", ".") + f" ({p:.2f}%)".replace(".", ",")
           for n, p in zip(contagem_classes, percentual_classes)]
eixo.bar_label(barras, labels=rotulos)
eixo.set_title("Distribuição da variável alvo (Occupancy)")
eixo.set_ylabel("Quantidade de registros")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/eda_02_distribuicao_occupancy.png", dpi=150)
plt.show()

# %%
correlacao = df_consolidado[colunas_sensores + ["Occupancy"]].corr()
print(correlacao["Occupancy"].drop("Occupancy").sort_values(ascending=False).round(4))

plt.figure(figsize=(8, 6))
sns.heatmap(correlacao, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Matriz de correlação de Pearson")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/eda_03_correlacao_pearson.png", dpi=150)
plt.show()

# %% [markdown]
# ### Interpretação da EDA
#
# - 12.417 registros, sem valores ausentes.
# - 75,67% desocupados: classes desbalanceadas, por isso a divisão será estratificada.
# - `Light` tem a maior correlação com `Occupancy` (0,92), seguida de `Temperature` (0,58) e `CO2` (0,37).
# - `CO2` é assimétrica à direita e `Light` tem mediana zero.
# - As escalas diferem muito entre os sensores: o KNN precisará de padronização.
# - Registros a cada minuto são quase idênticos, o que limita a generalização.
# - Correlação não indica causalidade.

# %% [markdown]
# ## FASE 02 - Limpeza e Tratamento de Dados
#
# Objetivo: preparar os dados para a modelagem, preservando todos os registros.
#
# A precisão decimal de cada sensor foi padronizada na camada tratada para uniformizar a representação numérica
# (decisão metodológica do projeto). A base consolidada mantém a precisão original e nenhum registro é removido;
# o arredondamento pode perder informação e não representa a resolução física dos sensores.

# %%
casas_decimais = {"Temperature": 1, "Humidity": 2, "Light": 1, "CO2": 1, "HumidityRatio": 5}

df_tratado = df_consolidado.copy()
df_tratado = df_tratado.round(casas_decimais)

# Cada alteração fica dentro de meia unidade da última casa (com folga para a representação binária)
for coluna, casas in casas_decimais.items():
    alteracao = (df_tratado[coluna] - df_consolidado[coluna]).abs()
    folga = 4 * np.finfo(float).eps * df_consolidado[coluna].abs().max()
    assert (alteracao <= 0.5 * 10 ** -casas + folga).all(), f"Alteração acima do limite em {coluna}."

assert df_tratado["Occupancy"].equals(df_consolidado["Occupancy"]) and df_tratado["date"].equals(df_consolidado["date"])
assert df_tratado.round(casas_decimais).equals(df_tratado), "A regra não é idempotente."

print(pd.DataFrame({
    "Casas": casas_decimais,
    "Valores modificados (%)": {c: round((df_tratado[c] != df_consolidado[c]).mean() * 100, 2) for c in casas_decimais},
    "Distintos antes": df_consolidado[colunas_sensores].nunique(),
    "Distintos depois": df_tratado[colunas_sensores].nunique(),
}))
print("\nPrimeiro registro antes e depois:")
print(pd.DataFrame({"Antes": df_consolidado.loc[0, colunas_sensores], "Depois": df_tratado.loc[0, colunas_sensores]}))

# %% [markdown]
# ### Duplicidades e valores ausentes
#
# Só linhas integralmente repetidas seriam removidas. Zeros em `Light` são leituras válidas.

# %%
duplicatas = df_tratado.duplicated().sum()
if duplicatas > 0:
    df_tratado = df_tratado.drop_duplicates().reset_index(drop=True)

repeticoes_sensores = df_tratado.duplicated(subset=colunas_sensores).sum()
classes_por_vetor = df_tratado.groupby(colunas_sensores)["Occupancy"].nunique()

print("Linhas integralmente duplicadas:", duplicatas)
print("Timestamps repetidos:", df_tratado["date"].duplicated().sum())
print("Repetições do vetor de sensores em instantes diferentes:", repeticoes_sensores)
print("Vetores de sensores associados a classes diferentes:", (classes_por_vetor > 1).sum())
print("\nValores ausentes por coluna:", df_tratado.isna().sum().to_dict())
print("Valores infinitos:", np.isinf(df_tratado[colunas_sensores]).sum().sum())
print("Leituras de Light iguais a zero:", (df_tratado["Light"] == 0).sum())

# %% [markdown]
# ### Simulação de imputação
#
# A base não tem ausentes; a imputação é simulada em uma cópia.
# Média para distribuições simétricas; mediana para assimétricas, por ser resistente a extremos.

# %%
print(pd.DataFrame({
    "Média": df_tratado[colunas_sensores].mean(),
    "Mediana": df_tratado[colunas_sensores].median(),
    "Assimetria": df_tratado[colunas_sensores].skew(),
}).round(4))

df_simulacao = df_tratado[["Humidity", "CO2"]].copy()
gerador = np.random.default_rng(42)
indices_humidity = gerador.choice(df_simulacao.index, size=50, replace=False)
indices_co2 = gerador.choice(df_simulacao.index, size=50, replace=False)
reais_humidity = df_simulacao.loc[indices_humidity, "Humidity"].copy()
reais_co2 = df_simulacao.loc[indices_co2, "CO2"].copy()
df_simulacao.loc[indices_humidity, "Humidity"] = np.nan
df_simulacao.loc[indices_co2, "CO2"] = np.nan

# Humidity é quase simétrica (média); CO2 é assimétrica à direita (mediana)
media_humidity = df_simulacao["Humidity"].mean()
mediana_co2 = df_simulacao["CO2"].median()
df_simulacao["Humidity"] = df_simulacao["Humidity"].fillna(media_humidity)
df_simulacao["CO2"] = df_simulacao["CO2"].fillna(mediana_co2)

print(f"\nHumidity imputada pela média: {media_humidity:.4f} | erro absoluto médio: "
      f"{(df_simulacao.loc[indices_humidity, 'Humidity'] - reais_humidity).abs().mean():.4f}")
print(f"CO2 imputado pela mediana: {mediana_co2:.1f} | erro absoluto médio: "
      f"{(df_simulacao.loc[indices_co2, 'CO2'] - reais_co2).abs().mean():.4f}")
print("Ausentes após a imputação:", df_simulacao.isna().sum().sum(), "| ausentes na base real:",
      df_tratado.isna().sum().sum())

# %% [markdown]
# ### Outliers
#
# Boxplots e critério IQR. Valores só seriam removidos se fossem fisicamente impossíveis.

# %%
fig, eixos = plt.subplots(1, 5, figsize=(16, 5))
for eixo, coluna in zip(eixos, colunas_sensores):
    eixo.boxplot(df_tratado[coluna])
    eixo.set_title(coluna)
    eixo.set_ylabel(unidades[coluna])
    eixo.set_xticks([])
fig.suptitle("Boxplots das variáveis ambientais")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/dp_01_boxplots.png", dpi=150)
plt.show()

linhas_iqr = []
for coluna in colunas_sensores:
    q1, q3 = df_tratado[coluna].quantile([0.25, 0.75])
    limite_inferior, limite_superior = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    fora = (df_tratado[coluna] < limite_inferior) | (df_tratado[coluna] > limite_superior)
    linhas_iqr.append({"Variável": coluna, "Limite inferior": limite_inferior, "Limite superior": limite_superior,
                       "Potenciais outliers": fora.sum(), "Percentual (%)": round(fora.mean() * 100, 2)})
print(pd.DataFrame(linhas_iqr).set_index("Variável"))

valores_impossiveis = ((df_tratado[["Light", "CO2", "HumidityRatio"]] < 0).sum().sum()
                       + ((df_tratado["Humidity"] < 0) | (df_tratado["Humidity"] > 100)).sum())
print("\nValores fisicamente impossíveis:", valores_impossiveis)

# %% [markdown]
# ### Validação e exportação
#
# Cada sensor é gravado com sua quantidade de casas; a recarga deve reproduzir a base exatamente.

# %%
df_tratado["date"] = pd.to_datetime(df_tratado["date"], format="%Y-%m-%d %H:%M:%S")

assert df_tratado.shape == (12417, 7), "Registros ou colunas alterados."
assert df_tratado.isna().sum().sum() == 0 and np.isfinite(df_tratado[colunas_sensores]).all().all()
assert df_tratado["Occupancy"].value_counts().to_dict() == {0: 9396, 1: 3021}, "Classes alteradas."


def formatar_para_exportacao(base, regra_casas):
    """Cópia para exportação: cada sensor vira texto com a sua quantidade fixa de casas."""
    copia = base.copy()
    for coluna, casas in regra_casas.items():
        copia[coluna] = base[coluna].map(lambda valor: f"{valor:.{casas}f}")
    return copia


formatar_para_exportacao(df_tratado, casas_decimais).to_csv(caminho_tratado, index=False,
                                                           date_format="%Y-%m-%d %H:%M:%S")
recarga = pd.read_csv(caminho_tratado, float_precision="round_trip")
recarga["date"] = pd.to_datetime(recarga["date"], format="%Y-%m-%d %H:%M:%S")
pd.testing.assert_frame_equal(df_tratado, recarga, check_exact=True)
print("Base tratada exportada e validada:", caminho_tratado, df_tratado.shape)

# %% [markdown]
# ### Interpretação do Data Prep
#
# - Nenhum ausente ou duplicata integral.
# - Média para `Humidity` (quase simétrica) e mediana para `CO2` (assimétrica à direita).
# - Outliers mantidos por serem plausíveis, sem evidência de erro.
# - Todos os 12.417 registros e as classes foram preservados.

# %% [markdown]
# ## FASE 03 - Feature Engineering
#
# Objetivo: relacionar CO2 e luminosidade em `CO2_Light_Ratio = CO2 / (Light + 1)`.
#
# A constante +1 evita a divisão por zero. O cálculo não usa o alvo.

# %%
df_features = df_tratado.copy()

# Verificação de ausentes, infinitos e valores negativos antes do cálculo
assert not df_features[["CO2", "Light"]].isna().any().any(), "Ausentes em CO2 ou Light."
assert np.isfinite(df_features[["CO2", "Light"]]).all().all() and (df_features["Light"] >= 0).all()

df_features["CO2_Light_Ratio"] = df_features["CO2"] / (df_features["Light"] + 1)

assert df_features["CO2_Light_Ratio"].notna().all() and np.isfinite(df_features["CO2_Light_Ratio"]).all()
print(df_features["CO2_Light_Ratio"].describe())

grupo_luz = np.where(df_features["Light"] == 0, "Light = 0", "Light > 0")
print("\n", df_features.groupby(grupo_luz)["CO2_Light_Ratio"].agg(["count", "min", "median", "max"]))
print("\nCorrelação com as variáveis de origem:")
print(pd.DataFrame({
    "Pearson": df_features[["CO2", "Light"]].corrwith(df_features["CO2_Light_Ratio"]),
    "Spearman": df_features[["CO2", "Light"]].corrwith(df_features["CO2_Light_Ratio"], method="spearman"),
}).round(4))

# %%
fig, eixos = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df_features["CO2_Light_Ratio"], bins=50, ax=eixos[0])
eixos[0].set_title("CO2_Light_Ratio — escala linear")
sns.histplot(df_features["CO2_Light_Ratio"], bins=50, log_scale=True, ax=eixos[1])
eixos[1].set_title("CO2_Light_Ratio — escala logarítmica (apenas visual)")
for eixo in eixos:
    eixo.set_xlabel("CO2 / (Light + 1)")
    eixo.set_ylabel("Frequência")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/fe_01_distribuicao_nova_variavel.png", dpi=150)
plt.show()

# Exportação com os sensores formatados e a nova variável em precisão integral
formatar_para_exportacao(df_features, casas_decimais).to_csv(caminho_features, index=False,
                                                            date_format="%Y-%m-%d %H:%M:%S")
recarga = pd.read_csv(caminho_features, float_precision="round_trip")
recarga["date"] = pd.to_datetime(recarga["date"], format="%Y-%m-%d %H:%M:%S")
pd.testing.assert_frame_equal(df_features, recarga, check_exact=True)
print("Base de Feature Engineering exportada e validada:", caminho_features, df_features.shape)

# %% [markdown]
# ### Interpretação da Feature Engineering
#
# - Sem ausentes ou infinitos.
# - Com `Light = 0`, o índice é igual a `CO2`: há redundância com os sensores originais.
# - Não foi demonstrado ganho preditivo consistente; a variável segue no fluxo exigido.

# %% [markdown]
# ## FASE 04 - Divisão e Balanceamento dos Dados
#
# Divisão estratificada de 80% para treino e 20% para teste, preservando a proporção das classes.
# A divisão ocorre antes do escalonamento para evitar Data Leakage.
#
# Limitação: registros vizinhos no tempo ficam em treino e teste, tornando o teste otimista.

# %%
atributos = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "CO2_Light_Ratio"]
X = df_features[atributos]
y = df_features["Occupancy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

assert X_train.index.intersection(X_test.index).empty, "Registros repetidos entre treino e teste."
assert len(X_train) == 9933 and len(X_test) == 2484

print(pd.DataFrame({
    "Registros": [len(y), len(y_train), len(y_test)],
    "Desocupados": [(y == 0).sum(), (y_train == 0).sum(), (y_test == 0).sum()],
    "Ocupados": [(y == 1).sum(), (y_train == 1).sum(), (y_test == 1).sum()],
    "Ocupados (%)": [y.mean() * 100, y_train.mean() * 100, y_test.mean() * 100],
}, index=["Base", "Treino", "Teste"]).round(4))

# %% [markdown]
# ## FASE 05 - Escalonamento de Variáveis (StandardScaler)
#
# Padronização dos atributos para o KNN, que usa distâncias.
# Ajuste somente no treino (`fit_transform`) e `transform` no teste, para evitar Data Leakage.
# A Árvore de Decisão não precisa de escala: cada divisão compara um único atributo com um limiar.

# %%
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=atributos, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=atributos, index=X_test.index)

print(pd.DataFrame({"Média aprendida": scaler.mean_, "Desvio aprendido": scaler.scale_}, index=atributos))
print("\nApós a padronização (média e desvio):")
print(pd.DataFrame({"Treino média": X_train_scaled.mean(), "Treino desvio": X_train_scaled.std(ddof=0),
                    "Teste média": X_test_scaled.mean(), "Teste desvio": X_test_scaled.std(ddof=0)}).round(4))

# Inversa: tolerância de 1e-12 vezes a maior magnitude de cada atributo (arredondamento de ponto flutuante)
reconstruido = scaler.inverse_transform(X_train_scaled)
assert np.allclose(reconstruido, X_train, rtol=0, atol=1e-12 * X_train.abs().max().to_numpy())
print("\nTransformação inversa reconstrói o treino:", True)

# %% [markdown]
# ### Interpretação do escalonamento
#
# - Treino padronizado com média 0 e desvio 1.
# - O teste usa os parâmetros do treino, por isso fica próximo, mas não igual.
# - Após a padronização, todos os atributos passam a contribuir para a distância.

# %% [markdown]
# ## FASE 06 - Ajuste de Hiperparâmetros e Combate ao Overfitting
#
# KNN com K = 3, 5, 7, 9 e 11 (Pipeline com StandardScaler); Árvore com `max_depth` = 3, 5, 10 e None.
# Seleção por validação cruzada estratificada (5 folds) somente no treino, antes de consultar o teste.

# %%
valores_k = [3, 5, 7, 9, 11]
valores_profundidade = [3, 5, 10, None]


def criar_knn(k):
    return Pipeline([("scaler", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean"))])


def criar_arvore(profundidade):
    return DecisionTreeClassifier(max_depth=profundidade, criterion="gini", random_state=42)


folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, y_train))
metricas_cv = {"acuracia": "accuracy", "f1": "f1", "balanced": "balanced_accuracy"}

linhas_cv = []
for modelo, criar, valores in [("KNN", criar_knn, valores_k), ("Árvore", criar_arvore, valores_profundidade)]:
    for valor in valores:
        resultado = cross_validate(criar(valor), X_train, y_train, cv=folds, scoring=metricas_cv,
                                   return_train_score=True)
        linhas_cv.append({
            "Modelo": modelo, "Valor": str(valor),
            "Treino (CV)": resultado["train_acuracia"].mean(),
            "Validação": resultado["test_acuracia"].mean(),
            "Desvio entre folds": resultado["test_acuracia"].std(),
            "Balanced accuracy": resultado["test_balanced"].mean(),
            "F1 ocupado": resultado["test_f1"].mean(),
            "Simplicidade": -valor if modelo == "KNN" else (np.inf if valor is None else valor),
        })
tabela_cv = pd.DataFrame(linhas_cv)
print(tabela_cv.drop(columns="Simplicidade").round(6).to_string(index=False))

# Seleção pela validação cruzada (antes de consultar o teste)
selecionados = {}
for modelo, grupo in tabela_cv.groupby("Modelo", sort=False):
    ordenado = grupo.sort_values(["Validação", "Balanced accuracy", "F1 ocupado", "Simplicidade"],
                                 ascending=[False, False, False, True])
    selecionados[modelo] = ordenado.iloc[0]["Valor"]
k_selecionado = int(selecionados["KNN"])
profundidade_selecionada = None if selecionados["Árvore"] == "None" else int(selecionados["Árvore"])
print("\nSelecionados pela validação cruzada: K =", k_selecionado, "| max_depth =", profundidade_selecionada)

# %% [markdown]
# ### Acurácia no treino e no teste
#
# Exigida pelo enunciado. O teste é descritivo e não altera a seleção.

# %%
linhas_treino_teste = []
for modelo, criar, valores in [("KNN", criar_knn, valores_k), ("Árvore", criar_arvore, valores_profundidade)]:
    for valor in valores:
        estimador = criar(valor).fit(X_train, y_train)
        acc_treino = accuracy_score(y_train, estimador.predict(X_train))
        acc_teste = accuracy_score(y_test, estimador.predict(X_test))
        linhas_treino_teste.append({"Modelo": modelo, "Valor": str(valor), "Acurácia treino": acc_treino,
                                    "Acurácia teste": acc_teste,
                                    "Treino − teste (p.p.)": (acc_treino - acc_teste) * 100})
tabela_treino_teste = pd.DataFrame(linhas_treino_teste).merge(
    tabela_cv[["Modelo", "Valor", "Validação"]], on=["Modelo", "Valor"])
print(tabela_treino_teste.round(4).to_string(index=False))

fig, eixos = plt.subplots(1, 2, figsize=(14, 5))
for eixo, modelo, rotulo in [(eixos[0], "KNN", "K (n_neighbors)"), (eixos[1], "Árvore", "max_depth")]:
    dados = tabela_treino_teste[tabela_treino_teste["Modelo"] == modelo]
    for coluna, marcador in [("Acurácia treino", "o"), ("Validação", "s"), ("Acurácia teste", "^")]:
        eixo.plot(dados["Valor"], dados[coluna] * 100, marker=marcador, label=coluna)
    eixo.set_title(f"{modelo}: acurácia por {rotulo}")
    eixo.set_xlabel(rotulo)
    eixo.set_ylabel("Acurácia (%)")
    eixo.legend()
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/modelagem_01_comparacao_hiperparametros.png", dpi=150)
plt.show()

# %% [markdown]
# ### Validação temporal complementar
#
# Treino com o passado e validação no bloco seguinte, para medir o efeito da proximidade temporal.

# %%
X_train_cronologico = X_train.sort_index()
y_train_cronologico = y_train.sort_index()

linhas_temporais = []
for fold, (pos_treino, pos_validacao) in enumerate(
        TimeSeriesSplit(n_splits=5, gap=60).split(X_train_cronologico), start=1):
    X_t, y_t = X_train_cronologico.iloc[pos_treino], y_train_cronologico.iloc[pos_treino]
    X_v, y_v = X_train_cronologico.iloc[pos_validacao], y_train_cronologico.iloc[pos_validacao]
    linha = {"Fold": fold, "Treino": len(X_t), "Validação": len(X_v), "Ocupados na validação": int(y_v.sum())}
    for modelo, estimador in [("KNN", criar_knn(k_selecionado)), ("Árvore", criar_arvore(profundidade_selecionada))]:
        linha[f"Acurácia {modelo}"] = accuracy_score(y_v, estimador.fit(X_t, y_t).predict(X_v))
    linhas_temporais.append(linha)
tabela_temporal = pd.DataFrame(linhas_temporais).set_index("Fold")
print(tabela_temporal.round(4))
print("\nMédia — KNN:", round(tabela_temporal["Acurácia KNN"].mean(), 6),
      "| Árvore:", round(tabela_temporal["Acurácia Árvore"].mean(), 6))

# %% [markdown]
# ### Interpretação dos hiperparâmetros
#
# - Selecionados pela maior acurácia média na validação cruzada: K = 3 e `max_depth` = 5 (K = 3 superou K = 5 por um registro).
# - Sinal de overfitting: na Árvore, o treino sobe com a profundidade (100% sem limite), mas a validação cruzada cai
#   (99,07% → 98,99% e 98,96%); a diferença treino−validação passa de 0,25 para 0,73 e 1,04 p.p.
# - No teste, as profundidades 10 e sem limite ficaram acima da 5 (99,11% e 99,24%, com 2 e 5 erros a menos),
#   mas o teste não foi usado como critério de seleção.
# - Estabilidade: no KNN, K = 3 tem treino e teste quase iguais (99,57% e 99,56%); na Árvore, a profundidade 5 tem
#   o menor desvio entre folds (0,14 p.p.) e a menor diferença treino−teste (0,24 p.p.).
# - Validação temporal: 94,62% (KNN) e 87,27% (Árvore), com queda em um período sem registros de ambientes ocupados (fold 3).

# %% [markdown]
# ## FASE 07 - Avaliação da Acurácia e Veredito Final
#
# Objetivo: comparar os modelos selecionados no teste, junto com um baseline (`DummyClassifier`).
#
# Falso positivo mantém o ambiente ligado sem ninguém; falso negativo o desliga com pessoas.

# %%
modelo_dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
modelo_knn = criar_knn(k_selecionado).fit(X_train, y_train)
modelo_arvore = criar_arvore(profundidade_selecionada).fit(X_train, y_train)
modelos = {"Dummy": modelo_dummy, f"KNN (K={k_selecionado})": modelo_knn,
           f"Árvore (max_depth={profundidade_selecionada})": modelo_arvore}


def avaliar(y_real, y_previsto):
    """Métricas da classe ocupada; precision indefinida (sem previsões positivas) aparece como NaN."""
    tn, fp, fn, tp = confusion_matrix(y_real, y_previsto, labels=[0, 1]).ravel()
    return {"Acurácia": accuracy_score(y_real, y_previsto),
            "Balanced accuracy": balanced_accuracy_score(y_real, y_previsto),
            "Precision": precision_score(y_real, y_previsto, zero_division=np.nan),
            "Recall": recall_score(y_real, y_previsto),
            "F1": f1_score(y_real, y_previsto, zero_division=np.nan),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}


previsoes_teste = pd.DataFrame({nome: modelo.predict(X_test) for nome, modelo in modelos.items()},
                               index=X_test.index)
tabela_teste = pd.DataFrame({nome: avaliar(y_test, previsoes_teste[nome]) for nome in modelos}).T.astype({"TN": int, "FP": int, "FN": int, "TP": int})
print("Teste oficial (2.484 registros):")
print(tabela_teste.to_string(float_format=lambda valor: f"{valor:.4f}"))

fig, eixos = plt.subplots(1, 3, figsize=(16, 4.5))
for eixo, nome in zip(eixos, modelos):
    ConfusionMatrixDisplay(confusion_matrix(y_test, previsoes_teste[nome], labels=[0, 1]),
                           display_labels=["Desocupado", "Ocupado"]).plot(ax=eixo, cmap="Blues", colorbar=False)
    eixo.set_title(nome)
    eixo.set_xlabel("Classe prevista")
    eixo.set_ylabel("Classe real")
    eixo.grid(False)
plt.suptitle("Matrizes de confusão no teste")
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/avaliacao_01_matrizes_confusao.png", dpi=150)
plt.show()

# %%
metricas_grafico = ["Acurácia", "Balanced accuracy", "Precision", "Recall", "F1"]
tabela_teste[metricas_grafico].astype(float).mul(100).T.plot(kind="bar", figsize=(11, 5), rot=0)
plt.ylim(0, 115)
plt.ylabel("%")
plt.title("Comparação das métricas no teste (precision do Dummy é indefinida)")
plt.legend(loc="upper center", ncol=3)
plt.tight_layout()
plt.savefig(f"{pasta_graficos}/avaliacao_02_comparacao_metricas.png", dpi=150)
plt.show()

# %% [markdown]
# ### Avaliação complementar no `datatraining.txt`
#
# Período intermediário da mesma coleta, com a mesma regra decimal e apenas `predict`. Não é validação externa.

# %%
df_complementar = pd.read_csv(f"{pasta_brutos}/datatraining.txt")
df_complementar = df_complementar.round(casas_decimais)
df_complementar["CO2_Light_Ratio"] = df_complementar["CO2"] / (df_complementar["Light"] + 1)
X_complementar = df_complementar[atributos]
y_complementar = df_complementar["Occupancy"]
assert X_complementar.shape == (8143, 6) and X_complementar.notna().all().all()

previsoes_complementar = pd.DataFrame({nome: modelo.predict(X_complementar) for nome, modelo in modelos.items()},
                                      index=X_complementar.index)
tabela_complementar = pd.DataFrame({nome: avaliar(y_complementar, previsoes_complementar[nome])
                                    for nome in modelos}).T.astype({"TN": int, "FP": int, "FN": int, "TP": int})
print("datatraining.txt (8.143 registros):")
print(tabela_complementar.to_string(float_format=lambda valor: f"{valor:.4f}"))

# %%
# Exportação dos resultados da versão acadêmica
tabela_treino_teste.to_csv(f"{pasta_resultados}/hiperparametros.csv", index=False)
tabela_temporal.to_csv(f"{pasta_resultados}/validacao_temporal.csv")
pd.concat({"teste": tabela_teste, "datatraining": tabela_complementar}, names=["Conjunto", "Modelo"]).to_csv(
    f"{pasta_resultados}/metricas_modelos.csv")
previsoes_teste.assign(date=df_features.loc[X_test.index, "date"], Occupancy=y_test).to_csv(
    f"{pasta_resultados}/previsoes_teste.csv", index_label="indice_original")
previsoes_complementar.assign(Occupancy=y_complementar).to_csv(
    f"{pasta_resultados}/previsoes_complementar.csv", index_label="id_original")
print("Resultados exportados em:", pasta_resultados)

# %% [markdown]
# ### Interpretação e veredito final
#
# | Protocolo | KNN (K = 3) | Árvore (`max_depth` = 5) |
# |---|---:|---:|
# | Validação cruzada | 99,17% | 99,07% |
# | **Teste oficial** | **99,56%** | 99,03% |
# | Erros no teste (FP / FN) | 11 (8 / 3) | 24 (20 / 4) |
# | Validação temporal | 94,62% | 87,27% |
# | `datatraining.txt` (FP / FN) | 95,71% (235 / 114) | 98,13% (134 / 18) |
#
# - Os dois modelos superam o baseline (75,68%, sem detectar ocupação).
# - **Vencedor acadêmico: KNN com K = 3**, com maior acurácia e menos erros no teste.
# - A Árvore é candidata alternativa para avaliação supervisionada, pelo melhor resultado no `datatraining.txt`.
# - Nenhum modelo está validado para operação autônoma.
# - O projeto não mede economia de energia.
# - Limitações: uma única sala, dependência temporal, classes desbalanceadas e forte dependência de `Light`.
# - Os modelos ainda não foram submetidos à validação industrial independente.

# %% [markdown]
# ### Nota sobre a precisão decimal
#
# A regra decimal foi adotada após uma primeira avaliação (análise de sensibilidade na versão completa).
# Com a precisão original, a seleção era K = 5 (99,40% no teste); a Árvore teve as mesmas previsões.
