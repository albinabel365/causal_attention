# Results (3 seeds, settings as in PROTOCOL.md, nothing tuned)

Raw per-run lines: results/log_seed{0,1,2}.txt. Per-run JSON: results/run_seed{0,1,2}.json.
Test set always unbiased (b = 0.5). Test accuracy at the epoch of best (biased) validation accuracy.

## Test accuracy (%), mean ± sd over seeds

| Model               | Unbiased train | b = 0.1    | b = 0.9    |
|---------------------|----------------|------------|------------|
| GCN                 | 86.3 ± 2.3     | 72.1 ± 0.6 | 74.3 ± 1.5 |
| GAT                 | 86.0 ± 1.5     | 73.3 ± 1.4 | 75.8 ± 1.5 |
| GCN + CAL           | 88.1 ± 1.5     | 76.2 ± 2.8 | 78.9 ± 2.2 |
| GCN + CAL w/o shuf. | 88.7 ± 1.3     | 76.2 ± 1.3 | 79.5 ± 1.7 |

Validation accuracy under bias was 91–95% for every model (it carries the training bias).

## Shortcut rate (b = 0.9): non-House graphs on a Tree background predicted House
GCN 30% · GAT 26% · GCN+CAL 23% · w/o shuffle 21%. Reference, unbiased-trained GCN: ~7%.

## Spotlight: mean causal node attention α_c, motif nodes vs background nodes
| Model               | b = 0.1       | b = 0.9       |
|---------------------|---------------|---------------|
| GCN + CAL           | 0.56 vs 0.71  | 0.76 vs 0.46  |
| GCN + CAL w/o shuf. | 0.53 vs 0.57  | 0.65 vs 0.50  |

## Reading
1. Shortcut confirmed: 12–14 point loss on the unbiased test, invisible on validation.
2. CAL recovers ~4–5 points and adds ~2 points without bias. Much smaller than the paper (which tuned λ, ~240-node graphs).
3. The random-shuffle term did not add accuracy here (contradicts the paper's "w/o RD" ablation at this scale).
4. Attention localises the motif at b = 0.9 (sharper with the shuffle) but not at b = 0.1.

## Deviations
Compute-only changes before the full run (see PROTOCOL.md): 40 epochs, edge-MLP hidden 16.
