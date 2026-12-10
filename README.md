# causal_attention

A small, CPU-only replication of the synthetic **SYN-b** experiment from

> Yongduo Sui, Xiang Wang, Jiancan Wu, Min Lin, Xiangnan He, Tat-Seng Chua.
> *Causal Attention for Interpretable and Generalizable Graph Classification.* KDD 2022.
> [arXiv:2112.15089](https://arxiv.org/abs/2112.15089) · [official code](https://github.com/yongduosui/CAL)

It accompanies the article *The Wok Problem: causal attention for graph classification*.

## Question
If a background pattern co-occurs with one class in training, do GCN and GAT learn it as a shortcut?
Does **Causal Attention Learning (CAL)** reduce the damage on an unbiased test set, and does its attention
actually land on the label-deciding motif?

## What's here
| File | What it is |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | Design, written before the first run (plus compute-only changes made before the full run) |
| [run.py](run.py) | Data generator, dense GCN / GAT, CAL (Eq. 6–15 and Algorithm 1 of the paper), training and evaluation |
| [RESULTS.md](RESULTS.md) | Summary tables and reading of the results |
| [results/](results/) | Raw per-run logs and JSON for each seed |

## Setup, in short
- Graphs: a 31-node background (balanced binary tree or Barabási–Albert graph) with one motif attached
  (house, cycle, 2×3 grid, diamond); the motif is the label. 10% random extra edges; one-hot degree features.
- 8,000 graphs; 5,600 train / 800 val / 1,600 test. Bias b sets how often House sits on a Tree background
  (the other classes use Tree with probability 1 − b). Train and validation are biased; **the test set is always unbiased**.
- 3 layers, 64 hidden, 40 epochs, Adam 1e-3, batch 128, 3 seeds. **λ₁ = λ₂ = 0.5, fixed in advance, not tuned.**

## Headline results (test accuracy %, mean ± sd over 3 seeds)
| Model | Unbiased train | b = 0.1 | b = 0.9 |
|---|---|---|---|
| GCN | 86.3 ± 2.3 | 72.1 ± 0.6 | 74.3 ± 1.5 |
| GAT | 86.0 ± 1.5 | 73.3 ± 1.4 | 75.8 ± 1.5 |
| GCN + CAL | 88.1 ± 1.5 | 76.2 ± 2.8 | 78.9 ± 2.2 |
| GCN + CAL w/o shuffle | 88.7 ± 1.3 | 76.2 ± 1.3 | 79.5 ± 1.7 |

- **The shortcut is real.** Biased training costs a plain GCN 12–14 points on the unbiased test, while validation stays at 91–95%.
- **CAL recovers about 4–5 points.** That's much less than the paper reports; the paper tuned λ and used ~240-node graphs.
- **The random-shuffle term added no accuracy here.** This contradicts the paper's "w/o RD" ablation at this scale.
- **CAL's attention localises the motif at b = 0.9 but not at b = 0.1.** Details are in [RESULTS.md](RESULTS.md).

## Run it
```bash
pip install -r requirements.txt
python -I run.py 0 1 2          # one process per seed also works: python -I run.py 0
```
Set `THREADS` to control PyTorch threads (default 4). One seed takes roughly 1–1.5 hours on a laptop CPU.

This is a scaled-down, independent re-implementation, not the authors' code. Differences from the paper are
listed in PROTOCOL.md.
