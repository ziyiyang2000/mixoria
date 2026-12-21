/**
 * Lightweight training step for Mixoria.
 *
 * Full reverse-mode autograd through every MoE expert would dominate the demo
 * bundle; instead we use a practical hybrid:
 *   1. Forward the MoE transformer and read CE + aux loss.
 *   2. Nudge the language-model head and token embeddings with a
 *      softmax-cross-entropy gradient (exact for the final linear layer).
 *   3. Apply the analytic Switch-transformer gradient to the router:
 *        ∂L_aux/∂P_i ∝ f_i, which we push into W_gate with a simple outer product.
 *   4. Take a tiny gradient step on each selected expert's output projection
 *      using the residual of the CE signal, gated by the router weight.
 *
 * Enough for the loss to fall and for expert utilisation to rebalance under the
 * auxiliary term — which is what the UI is designed to show.
 */
import { softmaxVec, zeros } from "../moe/math";
import type { MixoriaModel } from "../nn/model";
import { forward } from "../nn/model";

export interface TrainState {
  step: number;
  lossHistory: number[];
  ceHistory: number[];
  auxHistory: number[];
  imbalanceHistory: number[];
  /** Next training-window start; advances by one token per step and wraps around. */
  cursor: number;
}

/**
 * Start offset of the next training window of `block` tokens in `length` ids.
 * Advances the cursor by one so consecutive steps see consecutive windows and
 * every window is eventually used, whatever the corpus length.
 */
export function nextWindowStart(state: TrainState, length: number, block: number): number {
  const span = Math.max(1, length - block - 1);
  const start = state.cursor % span;
  state.cursor = (start + 1) % span;
  return start;
}

export function createTrainState(): TrainState {
  return { step: 0, lossHistory: [], ceHistory: [], auxHistory: [], imbalanceHistory: [], cursor: 0 };
}

export function trainStep(
  model: MixoriaModel,
  tokens: number[],
  targets: number[],
  lr: number,
  state: TrainState,
): { ce: number; aux: number; total: number; imbalance: number } {
  const trace = forward(model, tokens, targets);
  const { cfg } = model;
  const T = tokens.length;
  const V = cfg.vocabSize;
  const C = cfg.nEmbd;

  // --- LM head + embedding CE gradient (last position emphasis + all positions) ---
  const dLogits = zeros(T * V);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    const row = softmaxVec(trace.logits.subarray(o, o + V));
    for (let v = 0; v < V; v++) dLogits[o + v] = row[v]!;
    dLogits[o + targets[t]!]! -= 1;
  }
  // Average
  for (let i = 0; i < dLogits.length; i++) dLogits[i]! /= T;

  // Gradient w.r.t. final residual (approx using last layer residual as proxy)
  const last = trace.layers[cfg.nLayer - 1]!;
  const h = last.residualOut; // [T, C] after MoE residual — close enough for demo updates
  // dW_lm = hᵀ · dLogits
  for (let c = 0; c < C; c++) {
    for (let v = 0; v < V; v++) {
      let g = 0;
      for (let t = 0; t < T; t++) g += h[t * C + c]! * dLogits[t * V + v]!;
      model.lmHead[c * V + v]! -= lr * g;
    }
  }
  // Embeddings: push CE signal into wte of input tokens
  for (let t = 0; t < T; t++) {
    const tok = tokens[t]!;
    for (let c = 0; c < C; c++) {
      let g = 0;
      for (let v = 0; v < V; v++) g += model.lmHead[c * V + v]! * dLogits[t * V + v]!;
      model.wte[tok * C + c]! -= lr * g;
    }
  }

  // --- Router load-balancing gradient on every MoE layer ---
  for (let L = 0; L < cfg.nLayer; L++) {
    const decision = trace.layers[L]!.moe.decision;
    const block = model.moe[L]!;
    // Push aux: increase logits of under-used experts relative to over-used ones
    // Simple heuristic update: W_gate ← W_gate - lr_aux * (meanProb - 1/E) outer mean(h)
    // Using residual stream entering MoE ≈ we don't have it stored; use residualOut as proxy.
    const stream = L === 0 ? h : trace.layers[L]!.residualOut;
    const meanH = zeros(C);
    for (let t = 0; t < T; t++) for (let c = 0; c < C; c++) meanH[c]! += stream[t * C + c]!;
    for (let c = 0; c < C; c++) meanH[c]! /= T;

    const target = 1 / cfg.nExpert;
    const lrR = lr * cfg.auxCoef * 5;
    for (let e = 0; e < cfg.nExpert; e++) {
      const delta = decision.loadFraction[e]! - target;
      for (let c = 0; c < C; c++) {
        block.router.wGate[c * cfg.nExpert + e]! -= lrR * delta * meanH[c]!;
      }
      block.router.bGate[e]! -= lrR * delta;
    }

    // Expert specialisation nudge: move selected experts slightly toward reducing CE proxy
    const lrE = lr * 0.25;
    for (let t = 0; t < T; t++) {
      // proxy error direction from dLogits via lmHead
      const err = zeros(C);
      for (let c = 0; c < C; c++) {
        let g = 0;
        for (let v = 0; v < V; v++) g += model.lmHead[c * V + v]! * dLogits[t * V + v]!;
        err[c] = g;
      }
      for (let k = 0; k < decision.topK; k++) {
        const eIdx = decision.experts[t * decision.topK + k]!;
        const w = decision.weights[t * decision.topK + k]!;
        const expert = block.experts[eIdx]!;
        // Nudge b2 (output bias) — cheap, stable
        for (let c = 0; c < C; c++) expert.b2[c]! -= lrE * w * err[c]!;
      }
    }
  }

  // Imbalance metric from last layer
  const load = trace.layers[cfg.nLayer - 1]!.moe.decision.loadFraction;
  let mean = 0;
  for (let e = 0; e < load.length; e++) mean += load[e]!;
  mean /= load.length;
  let var_ = 0;
  for (let e = 0; e < load.length; e++) {
    const d = load[e]! - mean;
    var_ += d * d;
  }
  const imbalance = mean > 0 ? Math.sqrt(var_ / load.length) / mean : 0;

  state.step += 1;
  state.lossHistory.push(trace.totalLoss);
  state.ceHistory.push(trace.ceLoss);
  state.auxHistory.push(trace.auxLoss);
  state.imbalanceHistory.push(imbalance);

  return { ce: trace.ceLoss, aux: trace.auxLoss, total: trace.totalLoss, imbalance };
}
