<div align="center">

# 🧩 MIXORIA

### Mixture-of-Experts Routing Lab

[![CI](https://github.com/ziyiyang2000/mixoria/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/mixoria/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the MoE lab →](https://ziyiyang2000.github.io/mixoria/)**

**Watch sparse Mixture-of-Experts routing happen inside a tiny transformer, entirely in your browser.**
Mixoria replaces dense feed-forward blocks with a Switch-style top-`k` MoE: a learned router scores every
expert, keeps the top-`k`, and an auxiliary load-balancing loss pushes utilisation toward uniform.
Inspect token→expert assignment heatmaps, expert utilisation, activation energy and live training curves.

</div>

![Mixoria routing lab](docs/routing.png)

> Mixoria is a teaching-scale sparse language model: a few experts, character-level tokens and a short
> context. It uses the same MoE routing family as frontier sparse LLMs, but it is not a production model.

## Highlights

- **Sparse MoE block** — each token is dispatched to top-`k` experts; output is the gated sum of those experts' FFNs.
- **Switch-style auxiliary loss** — `L_aux = α · E · Σ fᵢ Pᵢ` encourages balanced expert load; watch imbalance (CV) move as you train.
- **Routing microscope** — token×expert probability heatmap with top-`k` outlines, utilisation bars vs the `1/E` target, and per-expert activation energy.
- **Tiny decoder-only transformer** — causal multi-head attention, pre-norm blocks, GELU expert MLPs, character vocabulary.
- **Trainable in-browser** — exact CE gradient on the LM head / embeddings plus analytic router updates and gated expert nudges; loss curves for total / CE / aux.
- **Bilingual UI** — English and 中文. If a routing prompt or generation prompt contains characters outside the selected corpus vocabulary, those characters are skipped and the page reports how many were skipped, instead of silently replacing the routing prompt with the corpus text.
- **Zero runtime dependencies** — TypeScript + Canvas 2D, deployed to GitHub Pages by CI.

## Architecture

```mermaid
flowchart LR
  subgraph tok [tokens]
    X[character ids]
  end
  subgraph block [MoE transformer block]
    A[causal MHA]
    R[router softmax]
    E0[expert 0]
    E1[expert 1]
    Ek[expert k…]
    G[gated sum]
  end
  X --> A --> R
  R --> E0 & E1 & Ek --> G
```

For each token hidden state `h`:

```
logits = W_gate h + b
probs  = softmax(logits)
keep top-k, renormalise → (eᵢ, wᵢ)
y = Σᵢ wᵢ · Expert_{eᵢ}(h)
L = CE(next-token) + L_aux
```

## Model sizes (default demo)

|      | Layers | Heads | d_model |  Experts | Top-k | Expert hidden |
| ---- | -----: | ----: | ------: | -------: | ----: | ------------: |
| Demo |      2 |     2 |      32 | 2–8 (UI) |   1–4 |            64 |

Parameter count is on the order of 10⁴–10⁵ depending on vocabulary and expert count — enough to see routing dynamics, not enough to compete with frontier MoE LLMs.

## Develop

```bash
npm ci
npm test
npm run dev
```

## License

MIT © Ziyi Yang
