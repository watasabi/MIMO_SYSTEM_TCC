# Rastreio da tabela `setpoint_ranking_final`

Para agentes: como achar e reusar cada modelo da tabela final.

`docs/resultados/setpoint_ranking_final_rastreio.csv` tem uma linha por modelo × cenário × fold
(20 × 6 × 5 = 600). As colunas:

- `chave`: o nome em `MODELS` de `notebooks/training/scripts/run_setpoint.py`.
- `modelo_benchmark`: a arquitetura em `run_cv_benchmark.py`.
- `caminho`: a rodada de onde vêm os números (`rapido` ou `optuna`).
- `sementes`: as sementes de teste da linha.
- `r2_teste_medio` e `r2_por_saida`: o R² de teste, médio e por saída.
- `resultados`: o jsonl de origem.
- `storage_optuna` e `study`: onde está a busca.
- `melhores_params`: os hiperparâmetros usados, em JSON.

## De onde vem cada modelo

| Caminho | Modelos | Hiperparâmetros | Sementes |
|---|---|---|---|
| `rapido` | GOTA, GOTA com atenção, GOTA-RX, GOTAS-A, GOTAS-AE, GOTAS-SS, GOTAS-W, GOTAS-LPV, GOTAS-ARX, CatBoost, Seq2seq-GNN | os melhores da busca de trajetória, em `optuna.db`, study `{modelo_benchmark}_{full\|pumps}_f{fold}` (o `sem_futuro` usa `pumps`) | 1 (42) |
| `optuna` | XGBoost, MPNN, GRU, SGN, MLP, ARMAX, LSTM, StemGNN, FourierGNN | busca própria, em `optuna_setpoint.db`, study `{chave}_{cenario}_f{fold}` | 3 (ARMAX: 1) |

Os jsonl e os bancos do Optuna ficam em `outputs/cv/`, que não é versionado.

Detalhes das duas rodadas:

- `rapido`: 30 tentativas e patience 25.
- `optuna`: 15 tentativas e patience 10.
- O GOTA e o GOTA com atenção treinam com falhas simuladas (`GOTA_FAILURES`).

## Reusar

Para carregar os hiperparâmetros:

```python
import csv, json
linhas = csv.DictReader(open("docs/resultados/setpoint_ranking_final_rastreio.csv"))
p = next(r for r in linhas if r["chave"] == "gotas_aex"
         and r["cenario"] == "sp_pumps_h12" and r["fold"] == "5")
params = json.loads(p["melhores_params"])
```

Para retreinar ou reavaliar, use os mesmos caminhos (da raiz do repo):

```bash
uv run --extra ml --extra tune --extra boost python \
    notebooks/training/scripts/run_setpoint.py rapido|optuna \
    --modelos gotas_aex --cenarios sp_pumps_h12
```

O script retoma pelo jsonl: os jobs que já estão no arquivo são pulados.
Para retreinar de novo, grave numa cópia do jsonl, sem apagar o original.
Os pesos treinados não foram salvos, só as métricas e os hiperparâmetros.
