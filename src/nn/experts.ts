/**
 * Expert MLPs and the sparse MoE block that dispatches tokens to top-k experts.
 *
 * Each expert is a two-layer FFN:  h → GELU(h W1 + b1) W2 + b2
 * The MoE output for a token is the gated sum of its selected experts' outputs.
 */
import { gelu, zeros } from "../moe/math";
import type { RouteDecision } from "../moe/router";
import { route, type RouterConfig, type RouterWeights } from "../moe/router";

export interface Expert {
  w1: Float32Array; // [C, H]
  b1: Float32Array; // [H]
  w2: Float32Array; // [H, C]
  b2: Float32Array; // [C]
}

export interface MoEBlock {
  router: RouterWeights;
  experts: Expert[];
  cfg: RouterConfig & { hidden: number };
}

export function initExpert(C: number, H: number, fill: (n: number) => Float32Array): Expert {
  return {
    w1: fill(C * H),
    b1: zeros(H),
    w2: fill(H * C),
    b2: zeros(C),
  };
}

export function runExpert(e: Expert, x: Float32Array, C: number, H: number): Float32Array {
  const hid = zeros(H);
  for (let j = 0; j < H; j++) {
    let s = e.b1[j]!;
    for (let i = 0; i < C; i++) s += x[i]! * e.w1[i * H + j]!;
    hid[j] = gelu(s);
  }
  const out = zeros(C);
  for (let j = 0; j < C; j++) {
    let s = e.b2[j]!;
    for (let i = 0; i < H; i++) s += hid[i]! * e.w2[i * C + j]!;
    out[j] = s;
  }
  return out;
}

export interface MoEResult {
  output: Float32Array; // [T, C]
  decision: RouteDecision;
  /** Per-expert mean absolute activation magnitude (for specialisation viz). */
  expertEnergy: Float32Array;
}

/** Apply MoE to residual stream x [T, C]. */
export function moeForward(block: MoEBlock, x: Float32Array, T: number): MoEResult {
  const C = block.cfg.nEmbd;
  const H = block.cfg.hidden;
  const decision = route(x, T, block.router, block.cfg);
  const output = zeros(T * C);
  const expertEnergy = zeros(block.cfg.nExpert);
  const expertHits = zeros(block.cfg.nExpert);

  for (let t = 0; t < T; t++) {
    const xt = x.subarray(t * C, (t + 1) * C);
    for (let k = 0; k < decision.topK; k++) {
      const eIdx = decision.experts[t * decision.topK + k]!;
      const w = decision.weights[t * decision.topK + k]!;
      const y = runExpert(block.experts[eIdx]!, xt, C, H);
      let energy = 0;
      for (let c = 0; c < C; c++) {
        output[t * C + c]! += w * y[c]!;
        energy += Math.abs(y[c]!);
      }
      expertEnergy[eIdx]! += energy / C;
      expertHits[eIdx]! += 1;
    }
  }
  for (let e = 0; e < block.cfg.nExpert; e++) {
    if (expertHits[e]! > 0) expertEnergy[e]! /= expertHits[e]!;
  }
  return { output, decision, expertEnergy };
}
