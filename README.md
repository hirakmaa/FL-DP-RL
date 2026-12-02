# FL-DP-RL

**Differentially Private Federated Learning with Graph Convolutional Relational Representations for Breast Cancer Diagnosis**

Reference implementation and experiment scripts for the paper. FL-DP-RL couples
(i) feature-tier–specific differential privacy with Rényi-DP composition for tight
privacy accounting, and (ii) a Graph Convolutional Network (GCN) that exploits
patient-level similarity topology, in a personalised (representation) federated
learning setting where per-client GCN encoders stay local and only the classifier
head is aggregated.

The code reproduces the main results on the Wisconsin Breast Cancer Diagnostic
dataset (WBCD): the privacy–utility comparison at a verified budget ε = 1.5, the
balanced membership-inference evaluation, and the privacy-budget allocation ablation.

---

## Repository layout

```
FL-DP-RL/
├── src/
│   └── fl_dp_rl.py          # main experiment script (training + DP + MIA + stats)
├── results/
│   ├── results.json         # summary results (means, s.d., paired tests, ablation)
│   └── results_per_seed.csv # per-seed accuracy and MIA for the 20-seed comparison
├── data/
│   └── README.md            # how the WBCD data is obtained (loaded from scikit-learn)
├── requirements.txt
├── LICENSE                  # MIT
└── README.md
```

## Installation

```bash
git clone https://github.com/hirakmaa/FL-DP-RL.git
cd FL-DP-RL
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch with [Opacus](https://opacus.ai/). A GPU is
optional (the script runs on CPU; WBCD is small).

## Running

```bash
python src/fl_dp_rl.py
```

This prints the result tables and writes `results.json` and
`results_per_seed.csv` to the working directory. The committed copies of these
files under `results/` were produced by the same script.

## Method summary

- **Federation.** FedAvg over the shared 2-layer MLP classifier head only; each
  client keeps its own 2-layer GCN encoder, so encoders and embeddings are never
  transmitted.
- **Graph.** Per-client cosine-similarity graph, threshold τ = 0.85, bounded
  degree d_max = 2, used as an implicit denoiser of the DP noise.
- **Differential privacy.** Per-example gradient clipping (clip norm 1.0) on the
  head; 2-hop group privacy for the 2-layer GCN (group size *k* = 1 + d_max² = 5);
  per-tier Gaussian noise calibrated with the subsampled-Gaussian RDP accountant
  (Opacus `get_noise_multiplier`); δ = 10⁻⁵. Every run **verifies** the achieved ε
  with an `RDPAccountant` at the end.
- **Feature tiers.** Identifier-correlated channels (radius/texture moments) receive
  the tightest per-tier budget, diagnostic channels a looser one, auxiliary channels
  the loosest. This is a privacy-driven design choice, not an accuracy optimisation
  (see the ablation below).
- **Membership-inference (MIA).** Loss-threshold attack evaluated on a **balanced**
  set of members and non-members, so the random-guess baseline is **50%**.

## Key results (WBCD, verified ε = 1.5, δ = 10⁻⁵)

**Main comparison — federated, non-IID per-client partition, 20 seeds**

| Method | Accuracy % (mean ± s.d.) | Balanced MIA % |
|---|---|---|
| FL-DP-RL (ours) | 87.8 ± 9.9 | 58.7 |
| Static DP-FL (uniform noise, no graph) | 87.6 ± 10.2 | 59.3 |
| Non-private FL+GCN | 88.9 ± 9.4 | 61.7 |

- FL-DP-RL vs Static DP-FL: Δ = 0.2 pp, **not significant** (paired t-test p = 0.56;
  Wilcoxon p = 1.00; Cohen's d_z = 0.13). The relational graph gives no measurable
  accuracy advantage over uniform DP noise on this small, low-dimensional dataset.
- FL-DP-RL vs non-private: Δ = 1.1 pp, not significant at the 5% level
  (paired t-test p = 0.08; d_z = −0.41).
- **Differential privacy significantly lowers empirical membership inference**:
  balanced MIA drops from 61.7% (non-private) to 58.7% (FL-DP-RL),
  paired t-test **p = 0.001**.

**Privacy-budget allocation ablation — 10 seeds**

| Per-tier ε allocation (total ε = 1.5) | Accuracy % (mean ± s.d.) | Balanced MIA % |
|---|---|---|
| Hierarchical (0.30 / 0.60 / 0.60) | 91.4 ± 6.7 | 57.3 |
| Uniform (0.50 / 0.50 / 0.50) | 91.4 ± 7.1 | 56.3 |
| Reverse (0.60 / 0.60 / 0.30) | 89.2 ± 6.8 | 57.6 |
| Strong-identifier (0.20 / 0.65 / 0.65) | 91.5 ± 6.0 | 57.8 |

The hierarchical and uniform allocations are statistically indistinguishable
(paired t-test p = 0.87); the hierarchical split is retained for interpretability
(concentrating the tightest budget on the most re-identifying features), not for a
measured accuracy gain.

> **Note on data scale.** WBCD is a small benchmark (569 samples); the per-client
> partition leaves ≈91 training samples per client, which is why seed-to-seed
> variation is large (± ≈10 pp). Validation on a substantially larger cohort is the
> priority for future work.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{chakraborty_fldprl_2026,
  title   = {Differentially Private Federated Learning with Graph Convolutional
             Relational Representations for Breast Cancer Diagnosis},
  author  = {Chakraborty, Bodhi and Pal, Aviroop and Ghoshal, Soumili and
             Das, Prabhat and Mazumdar, Hirak and Singh, Sunil Kumar},
  journal = {Discover Artificial Intelligence},
  year    = {2026},
  note    = {Springer Nature}
}
```

## License

Released under the [MIT License](LICENSE).
