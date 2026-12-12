/**
 * Sparse Mixture-of-Experts router.
 *
 * For each token hidden state h ∈ R^C:
 *   logits = W_gate · h + b          (shape [E])
 *   probs  = softmax(logits)
 *   keep the top-k experts, renormalise their probs, and dispatch.
 *
 * The Switch / GShard auxiliary load-balancing loss encourages uniform expert
 * utilisation:
 *   L_aux = α · E · Σ_i f_i · P_i
 * where f_i is the fraction of tokens routed to expert i (hard assignment of the
 * top-1 expert) and P_i is the mean router probability for expert i.
 */
import { matmul, softmaxRows, zeros } from "./math";

export interface RouterConfig {
  nEmbd: number;
  nExpert: number;
  topK: number;
  auxCoef: number;
}

export interface RouterWeights {
  /** [C, E] */
  wGate: Float32Array;
  /** [E] */
  bGate: Float32Array;
}

export interface RouteDecision {
  /** For each token t and slot k: expert index. Shape [T * topK]. */
  experts: Int32Array;
  /** Corresponding gate weights (renormalised over the kept experts). [T * topK] */
  weights: Float32Array;
  /** Full soft router probabilities. [T * E] */
  probs: Float32Array;
  /** Softmax logits before top-k. [T * E] */
  logits: Float32Array;
  /** Fraction of tokens whose top-1 expert is i. [E] */
  loadFraction: Float32Array;
  /** Mean router probability per expert. [E] */
  meanProb: Float32Array;
  /** Switch-style auxiliary loss value. */
  auxLoss: number;
  /** Shannon entropy of the mean router distribution (nats). */
  entropy: number;
  T: number;
  E: number;
  topK: number;
}

export function initRouterWeights(
  cfg: RouterConfig,
  scale = 0.02,
  fill: (n: number) => Float32Array,
): RouterWeights {
  const wGate = fill(cfg.nEmbd * cfg.nExpert);
  for (let i = 0; i < wGate.length; i++) wGate[i]! *= scale;
  return { wGate, bGate: zeros(cfg.nExpert) };
}

/** Route a batch of token hidden states [T, C]. */
export function route(h: Float32Array, T: number, weights: RouterWeights, cfg: RouterConfig): RouteDecision {
  const { nEmbd: C, nExpert: E, topK, auxCoef } = cfg;
  const logits = zeros(T * E);
  matmul(h, weights.wGate, logits, T, C, E);
  for (let t = 0; t < T; t++) {
    for (let e = 0; e < E; e++) logits[t * E + e]! += weights.bGate[e]!;
  }
  const probs = zeros(T * E);
  softmaxRows(logits, probs, T, E);

  const experts = new Int32Array(T * topK);
  const gateW = zeros(T * topK);
  const loadCount = zeros(E);
  const meanProb = zeros(E);

  for (let t = 0; t < T; t++) {
    const base = t * E;
    // Collect (prob, expert) and pick top-k without allocating objects heavily.
    const idx = new Int32Array(E);
    for (let e = 0; e < E; e++) idx[e] = e;
    idx.sort((a, b) => probs[base + b]! - probs[base + a]!);
    let sum = 0;
    for (let k = 0; k < topK; k++) sum += probs[base + idx[k]!]!;
    const inv = sum > 0 ? 1 / sum : 0;
    for (let k = 0; k < topK; k++) {
      const e = idx[k]!;
      experts[t * topK + k] = e;
      gateW[t * topK + k] = probs[base + e]! * inv;
    }
    loadCount[idx[0]!]! += 1;
    for (let e = 0; e < E; e++) meanProb[e]! += probs[base + e]!;
  }

  const loadFraction = zeros(E);
  for (let e = 0; e < E; e++) {
    loadFraction[e] = loadCount[e]! / T;
    meanProb[e]! /= T;
  }

  let aux = 0;
  for (let e = 0; e < E; e++) aux += loadFraction[e]! * meanProb[e]!;
  aux *= auxCoef * E;

  let entropy = 0;
  for (let e = 0; e < E; e++) {
    const p = meanProb[e]!;
    if (p > 1e-12) entropy -= p * Math.log(p);
  }

  return {
    experts,
    weights: gateW,
    probs,
    logits,
    loadFraction,
    meanProb,
    auxLoss: aux,
    entropy,
    T,
    E,
    topK,
  };
}

/** Coefficient of variation of expert load (0 = perfectly balanced). */
export function loadImbalance(loadFraction: Float32Array): number {
  const E = loadFraction.length;
  let mean = 0;
  for (let e = 0; e < E; e++) mean += loadFraction[e]!;
  mean /= E;
  if (mean < 1e-12) return 0;
  let var_ = 0;
  for (let e = 0; e < E; e++) {
    const d = loadFraction[e]! - mean;
    var_ += d * d;
  }
  return Math.sqrt(var_ / E) / mean;
}
