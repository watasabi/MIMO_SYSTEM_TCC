# Contexto: nova rodada de resultados (setpoint), 26/11/2026

O artigo do TCC precisa ser atualizado, porque mudaram o protocolo
experimental, os modelos comparados e os números. Antes de editar o artigo,
leia `docs/14_guia-de-edicao-do-artigo.md` (regras do template e armadilhas
conhecidas) e `AGENT.md`.

## O que mudou

1. **Cenários.** O artigo usava a trajetória completa das entradas futuras
   (`full` e `pumps`, 12 h). Ela deixou de ser o cenário principal. Agora o
   modelo conhece só o **setpoint u(t+H)**, ou seja, o valor das entradas no
   fim do horizonte, e não a trajetória. São 6 cenários:
   - `sp_full`: setpoint das bombas e da vazão de entrada;
   - `sp_pumps`: só o setpoint das bombas;
   - `sem_futuro`: nenhuma entrada futura.

   Cada um aparece em dois horizontes, H = 6 h e H = 12 h. A validação
   cruzada temporal continua com os mesmos 5 folds.
2. **Modelos.** São 20, incluindo as variantes do GOTA:
   - GOTA (`gotas_aex`, o modelo do artigo);
   - GOTA com atenção (`gotas_aex_att`);
   - GOTA-RX (`gota_rx`), o GOTA com FIR, ARX e lag sazonal sob L2;
   - GOTAS-A, -AE, -SS, -W, -LPV e -ARX;
   - mais os baselines.

   Todos passaram por otimização de hiperparâmetros com Optuna. No modo
   setpoint, cada passo k lê u(t+H) com um ganho próprio: o argumento
   `setpoint=True` no GOTA, ou o `SetpointGainWrapper` em
   `src/mimo_sys/training/setpoint.py` nos outros modelos.
3. **Resultado principal.** O GOTA fica em 1º na média
   (R² = 0,723), praticamente empatado com o GOTA com atenção (0,722) e
   com o XGBoost (0,720). As diferenças estão dentro do desvio entre folds
   (±0,07 a ±0,10).
   - O GOTA vence nos dois `sp_full`; o XGBoost, nos outros quatro cenários.
   - O CatBoost cai para 8º, puxado pelos `sp_full`.
   - As redes recorrentes e as GNNs espectrais ficam bem abaixo.
   - StemGNN e FourierGNN divergem em folds do `sem_futuro_h12`.
   - Conhecer o setpoint ajuda pouco: de +0,005 a +0,02 de R² sobre o
     `sem_futuro`.

## Fontes

- **Tabela do artigo**: `docs/resultados/setpoint_ranking_final.md` (e o
  `.csv`). A ordem e os números estão fixados; não regenere a tabela.
- **Rastreio**: `docs/resultados/setpoint_ranking_final_rastreio.csv` tem,
  por modelo × cenário × fold, os hiperparâmetros, as sementes, o R² por
  saída, o study do Optuna e o jsonl de origem. O guia de uso está em
  `docs/resultados/setpoint_ranking_final_rastreio.md`.
- **Brutos** (não versionados, só na máquina local):
  - `outputs/cv/setpoint_rapido.jsonl` e `outputs/cv/setpoint_optuna.jsonl`;
  - os bancos `outputs/cv/optuna.db` e `outputs/cv/optuna_setpoint.db`.
- **Scripts**: `notebooks/training/scripts/run_setpoint.py`, com o painel em
  `run_setpoint_live.py`.

## O que fazer no artigo

1. **Metodologia.** Descrever os cenários de setpoint e de sem futuro, os
   dois horizontes, a lista de modelos e a otimização com Optuna.
2. **Resultados.** Trocar a tabela principal pela nova e reescrever a
   discussão:
   - o empate técnico entre GOTA e XGBoost;
   - onde o GOTA vence e onde perde;
   - o pequeno valor do setpoint sobre o `sem_futuro`.
3. **Conferir as figuras e números antigos.** Tudo o que vem da rodada de
   trajetória completa (`run_cv_all.py`, `report_cv_extended.py`,
   `figure_cv_*.py`) precisa ser refeito para os novos cenários ou ficar
   explicitamente como resultado do cenário de trajetória.
4. **Conclusão e resumo.** Atualizar os números citados.

## Testes estatísticos e de avaliação

Estes testes precisam ser refeitos. O script atual,
`notebooks/training/scripts/report_residuals_stats.py`, lê a rodada antiga
(`outputs/cv/preds`, `report_extended.json`, os cenários `full` e `pumps`).

- **Friedman + Nemenyi**: dá para fazer só com os jsonl, porque já há
  R² por fold. Os blocos agora são 6 cenários × 5 folds = 30. Use as
  mesmas linhas da tabela final, com a fonte de cada modelo indicada no
  rastreio.
- **Resíduos** (ACF, Ljung-Box, Billings, teste t, Shapiro-Wilk, Q-Q): o
  `run_setpoint.py` **não salva previsões nem pesos**, só métricas.
  - É preciso retreinar com os hiperparâmetros do rastreio (semente 42),
    salvando as previsões de teste.
  - Esse retreino é para os modelos que entram no diagnóstico: no mínimo
    GOTA, XGBoost e CatBoost.
  - Depois, adapte o `report_residuals_stats.py` aos novos cenários.
- **Tabela de hiperparâmetros**: sai direto da coluna `melhores_params` do
  rastreio.

## Pontos de atenção

- **ARMAX.** Dá exatamente o mesmo R² nos três cenários de cada horizonte
  (0,514 em 6 h e −0,101 em 12 h). É provável que ele não esteja lendo o
  setpoint. Investigue antes de citar esse resultado.
- **Sementes.** CatBoost e a família GOTA têm 1 semente (42); os demais
  modelos têm 3 (o ARMAX, 1).
- **Commits.** Siga o Conventional Commits. Nenhum agente pode aparecer
  como coautor.
