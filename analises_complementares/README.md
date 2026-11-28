# Análises complementares

Esta pasta guarda a **versão completa** do projeto, `ocupacao_inteligente_completo.py`. Ela é uma cópia, sem alterações, do script principal antes da refatoração acadêmica (checkpoint técnico 15.0.3), com 223 células e todas as auditorias da Fase 1 à Fase 7. SHA-256 de referência (conteúdo com finais de linha LF, como no repositório): `1a9430eab80871f665f0e441ce67d40461f49f27c939fe49be6efce7566e1ec4`.

O script principal, `ocupacao_inteligente.py`, é a versão acadêmica: mais curto, independente e suficiente para o enunciado. As duas versões produzem os mesmos dados, índices, folds, hiperparâmetros, previsões e métricas principais.

## O que existe só na versão completa

| Análise | Fase |
|---|---|
| Auditoria da regra decimal: precisão textual das fontes, empates de arredondamento e cardinalidade | 02 |
| Dependência temporal: autocorrelação e proximidade entre treino, validação e teste | 01, 04 e 06 |
| Validação matemática do StandardScaler e influência da escala nas distâncias (1.000 pares) | 05 |
| Comparação entre 5 e 6 atributos (efeito da `CO2_Light_Ratio`) | 06 |
| Comparação pareada dos erros e teste exato de McNemar (exploratório, não confirmatório, por causa da dependência temporal) | 07 |
| Análise dos erros perto das transições de ocupação e cenários hipotéticos de custo | 07 |
| Comparação histórica com a versão anterior à regra decimal | Revisão |

## Execução

Execute a partir da **raiz do repositório**, pois os caminhos são relativos:

```powershell
.\.venv\Scripts\python.exe analises_complementares\ocupacao_inteligente_completo.py
```

Usa as mesmas dependências do `requirements.txt` e leva cerca de 35 segundos. A comparação histórica lê `resultados/referencia_historica/resultados_versao_precisao_integral.csv`.

## Cuidados

- O script grava as bases em `dados/consolidados/`, `dados/tratados/` e `dados/features/` (idênticas às da versão acadêmica), 16 gráficos em `resultados/graficos/` e 10 CSVs em `resultados/modelagem/`. Ele não altera `resultados/*/academico/`.
- Os arquivos gerados são reproduzidos byte a byte. Para auditorias, prefira executar em uma cópia isolada do projeto, para não sobrescrever os resultados versionados por engano.
