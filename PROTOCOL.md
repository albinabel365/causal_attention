# Protocol (written before the first run)

## Question
A small CPU replication of the synthetic SYN-b experiment in Sui et al., *Causal Attention for
Interpretable and Generalizable Graph Classification* (KDD 2022, arXiv 2112.15089).
When a background pattern co-occurs with one class in training, do GCN / GAT learn it as a shortcut,
and does Causal Attention Learning (CAL) reduce the damage on an unbiased test set?

## Data (scaled down from the paper: ~40 nodes per graph instead of ~240)
- Background ("trivial") subgraph, one of two types with similar node counts:
  - Tree: balanced binary tree of depth 4 (31 nodes)
  - BA: Barabási–Albert graph, n = 31, m = 2
- Signature ("causal") motif, one of four classes, shapes following the paper's Figure 3:
  House (5 nodes), Cycle (6-ring), Grid (2×3 ladder, 6 nodes), Diamond (6 nodes: apex, two pairs, base,
  each level a triangle with the next, so it contains triangles and the ladder does not; see code).
- Motif attached to a random background node by one edge, then 10% extra random edges added.
- Node feature: one-hot degree, clipped at 19 (20 dims). Same as the paper.
- 8,000 graphs, 2,000 per class. Train/val/test = 5,600 / 800 / 1,600.
- Bias b: fraction of House graphs on a Tree background; the other three classes use Tree with prob 1 − b.
  Train and val share the bias b. **Test is always unbiased (b = 0.5).**
- Conditions: b ∈ {0.1, 0.5, 0.9}.

## Models (all: 3 message-passing layers, 64 hidden, sum readout, Adam lr 1e-3, batch 128, 40 epochs)
- GCN (dense, symmetric normalisation with self-loops)
- GAT (4 heads × 16, LeakyReLU 0.2)
- GCN + CAL: GCN encoder; node-attention MLP and edge-attention MLP, softmax over {causal, trivial};
  edge MLP hidden size 16; one GCN layer per branch; three classifiers Φc, Φt, Φ. Loss = Lsup + λ1·Lunif + λ2·Lcaus,
  **λ1 = λ2 = 0.5 fixed in advance** (the paper searched λ; we do not tune).
  Random addition: h_c(k) + h_t(shuffle(k)) within the batch. Prediction at test time: Φc(h_c).
- GCN + CAL w/o shuffle: identical, but h_c(k) + h_t(k) (the paper's "w/o RD" ablation).

## Selection and metrics
- 3 seeds per (model, b). Report test accuracy at the epoch with the best **validation** accuracy
  (validation carries the training bias, as it would in practice). Mean ± std over seeds.
- Shortcut rate: share of unbiased-test graphs with a Tree background whose true class is not House
  that are predicted House (the paper's Figure 8 effect). Computed for b = 0.9.
- Spotlight check (CAL only): mean causal node-attention α_c on motif nodes vs on background nodes.

Nothing is tuned after seeing results. If CAL does not help here, that is reported as is.

## Changes before the full run (compute only, no results seen)
- Epochs 60 → 40 and edge-attention MLP hidden 64 → 16, after a 1–2 epoch timing smoke test showed ~30 s/epoch for CAL on CPU.
