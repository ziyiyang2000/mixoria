/**
 * Tiny decoder-only transformer whose feed-forward blocks are sparse MoE layers.
 * Character-level vocabulary; forward pass records routing decisions for the UI.
 */
import { layerNorm, matmul, zeros, crossEntropy } from "../moe/math";
import { Random } from "../moe/rng";
import { causalAttention } from "./attention";
import { initExpert, moeForward, type MoEBlock, type MoEResult } from "./experts";
import { initRouterWeights, type RouterConfig } from "../moe/router";

export interface MixoriaConfig {
  vocabSize: number;
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  nExpert: number;
  topK: number;
  expertHidden: number;
  auxCoef: number;
}

export interface LayerTrace {
  attnMaps: Float32Array[];
  moe: MoEResult;
  residualOut: Float32Array;
}

export interface ForwardTrace {
  tokens: number[];
  layers: LayerTrace[];
  logits: Float32Array;
  ceLoss: number;
  auxLoss: number;
  totalLoss: number;
}

export interface MixoriaModel {
  cfg: MixoriaConfig;
  wte: Float32Array;
  wpe: Float32Array;
  ln1g: Float32Array[];
  ln1b: Float32Array[];
  ln2g: Float32Array[];
  ln2b: Float32Array[];
  wQkv: Float32Array[];
  wProj: Float32Array[];
  moe: MoEBlock[];
  lnfG: Float32Array;
  lnfB: Float32Array;
  lmHead: Float32Array;
}

function fillNormal(rng: Random, n: number, std: number): Float32Array {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = rng.normal(0, std);
  return a;
}

export function createModel(cfg: MixoriaConfig, seed = 42): MixoriaModel {
  const rng = new Random(seed);
  const C = cfg.nEmbd;
  const routerCfg: RouterConfig = {
    nEmbd: C,
    nExpert: cfg.nExpert,
    topK: cfg.topK,
    auxCoef: cfg.auxCoef,
  };
  const moe: MoEBlock[] = [];
  const ln1g: Float32Array[] = [];
  const ln1b: Float32Array[] = [];
  const ln2g: Float32Array[] = [];
  const ln2b: Float32Array[] = [];
  const wQkv: Float32Array[] = [];
  const wProj: Float32Array[] = [];

  for (let L = 0; L < cfg.nLayer; L++) {
    ln1g.push(filledOnes(C));
    ln1b.push(zeros(C));
    ln2g.push(filledOnes(C));
    ln2b.push(zeros(C));
    wQkv.push(fillNormal(rng, C * 3 * C, 0.02));
    wProj.push(fillNormal(rng, C * C, 0.02));
    const experts = [];
    for (let e = 0; e < cfg.nExpert; e++) {
      experts.push(initExpert(C, cfg.expertHidden, (n) => fillNormal(rng, n, 0.02)));
    }
    moe.push({
      router: initRouterWeights(routerCfg, 0.02, (n) => fillNormal(rng, n, 1)),
      experts,
      cfg: { ...routerCfg, hidden: cfg.expertHidden },
    });
  }

  return {
    cfg,
    wte: fillNormal(rng, cfg.vocabSize * C, 0.02),
    wpe: fillNormal(rng, cfg.blockSize * C, 0.02),
    ln1g,
    ln1b,
    ln2g,
    ln2b,
    wQkv,
    wProj,
    moe,
    lnfG: filledOnes(C),
    lnfB: zeros(C),
    lmHead: fillNormal(rng, C * cfg.vocabSize, 0.02),
  };
}

function filledOnes(n: number): Float32Array {
  const a = new Float32Array(n);
  a.fill(1);
  return a;
}

export function parameterCount(m: MixoriaModel): number {
  const c = m.cfg;
  let n = m.wte.length + m.wpe.length + m.lnfG.length + m.lnfB.length + m.lmHead.length;
  for (let L = 0; L < c.nLayer; L++) {
    n += m.ln1g[L]!.length + m.ln1b[L]!.length + m.ln2g[L]!.length + m.ln2b[L]!.length;
    n += m.wQkv[L]!.length + m.wProj[L]!.length;
    n += m.moe[L]!.router.wGate.length + m.moe[L]!.router.bGate.length;
    for (const e of m.moe[L]!.experts) n += e.w1.length + e.b1.length + e.w2.length + e.b2.length;
  }
  return n;
}

export function forward(model: MixoriaModel, tokens: number[], targets?: number[]): ForwardTrace {
  const { cfg } = model;
  const T = tokens.length;
  const C = cfg.nEmbd;
  if (T === 0 || T > cfg.blockSize) throw new Error(`sequence length ${T} out of range`);

  const x = zeros(T * C);
  for (let t = 0; t < T; t++) {
    const tok = tokens[t]!;
    for (let c = 0; c < C; c++) x[t * C + c] = model.wte[tok * C + c]! + model.wpe[t * C + c]!;
  }

  const layers: LayerTrace[] = [];
  let auxLoss = 0;

  for (let L = 0; L < cfg.nLayer; L++) {
    const nx = zeros(T * C);
    layerNorm(x, model.ln1g[L]!, model.ln1b[L]!, nx, T, C);
    const attnMaps: Float32Array[] = [];
    const attn = causalAttention(nx, model.wQkv[L]!, model.wProj[L]!, T, C, cfg.nHead, attnMaps);
    for (let i = 0; i < x.length; i++) x[i]! += attn[i]!;

    const nx2 = zeros(T * C);
    layerNorm(x, model.ln2g[L]!, model.ln2b[L]!, nx2, T, C);
    const moe = moeForward(model.moe[L]!, nx2, T);
    for (let i = 0; i < x.length; i++) x[i]! += moe.output[i]!;
    auxLoss += moe.decision.auxLoss;
    layers.push({ attnMaps, moe, residualOut: x.slice() });
  }

  const normed = zeros(T * C);
  layerNorm(x, model.lnfG, model.lnfB, normed, T, C);
  const logits = zeros(T * cfg.vocabSize);
  matmul(normed, model.lmHead, logits, T, C, cfg.vocabSize);

  let ceLoss = 0;
  if (targets && targets.length === T) {
    ceLoss = crossEntropy(logits, targets, T, cfg.vocabSize);
  }
  auxLoss /= cfg.nLayer;

  return {
    tokens,
    layers,
    logits,
    ceLoss,
    auxLoss,
    totalLoss: ceLoss + auxLoss,
  };
}

/** Greedy / sampled next-token from the last position. */
export function sampleNext(
  logits: Float32Array,
  T: number,
  V: number,
  temperature: number,
  rng: Random,
): number {
  const o = (T - 1) * V;
  const scaled = new Float32Array(V);
  let max = -Infinity;
  for (let v = 0; v < V; v++) {
    scaled[v] = logits[o + v]! / Math.max(temperature, 1e-6);
    max = Math.max(max, scaled[v]!);
  }
  let sum = 0;
  for (let v = 0; v < V; v++) {
    scaled[v] = Math.exp(scaled[v]! - max);
    sum += scaled[v]!;
  }
  let r = rng.next() * sum;
  for (let v = 0; v < V; v++) {
    r -= scaled[v]!;
    if (r <= 0) return v;
  }
  return V - 1;
}
