import { describe, expect, it } from "vitest";
import { Random } from "../src/moe/rng";
import { route, loadImbalance, initRouterWeights } from "../src/moe/router";
import { zeros } from "../src/moe/math";

describe("MoE router", () => {
  it("top-k experts are distinct and weights sum to 1", () => {
    const cfg = { nEmbd: 8, nExpert: 4, topK: 2, auxCoef: 0.01 };
    const rng = new Random(1);
    const weights = initRouterWeights(cfg, 0.5, (n) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = rng.normal(0, 0.5);
      return a;
    });
    const T = 5;
    const h = new Float32Array(T * cfg.nEmbd);
    for (let i = 0; i < h.length; i++) h[i] = rng.normal();
    const d = route(h, T, weights, cfg);
    expect(d.T).toBe(T);
    expect(d.E).toBe(4);
    expect(d.topK).toBe(2);
    for (let t = 0; t < T; t++) {
      const e0 = d.experts[t * 2]!;
      const e1 = d.experts[t * 2 + 1]!;
      expect(e0).not.toBe(e1);
      const wsum = d.weights[t * 2]! + d.weights[t * 2 + 1]!;
      expect(wsum).toBeCloseTo(1, 5);
      let psum = 0;
      for (let e = 0; e < 4; e++) psum += d.probs[t * 4 + e]!;
      expect(psum).toBeCloseTo(1, 5);
    }
  });

  it("uniform router yields balanced load and low imbalance", () => {
    const cfg = { nEmbd: 4, nExpert: 4, topK: 1, auxCoef: 0.01 };
    const weights = {
      wGate: zeros(cfg.nEmbd * cfg.nExpert),
      bGate: zeros(cfg.nExpert),
    };
    const T = 64;
    const h = new Float32Array(T * cfg.nEmbd);
    // Identical hidden states → identical probs → top-1 always expert 0 with zero bias.
    // Give tiny unique biases via hidden content: use orthonormal-ish rows through wGate identity-like.
    for (let e = 0; e < 4; e++) weights.wGate[e * 4 + e] = 1; // wait layout is [C,E] = c*E+e
    // Fix: wGate[c * E + e]
    weights.wGate.fill(0);
    for (let e = 0; e < 4; e++) weights.wGate[e * cfg.nExpert + e] = 5;

    for (let t = 0; t < T; t++) {
      const e = t % 4;
      h[t * 4 + e] = 1;
    }
    const d = route(h, T, weights, cfg);
    for (let e = 0; e < 4; e++) {
      expect(d.loadFraction[e]!).toBeCloseTo(0.25, 2);
    }
    expect(loadImbalance(d.loadFraction)).toBeLessThan(0.15);
  });

  it("aux loss is non-negative and scales with auxCoef", () => {
    const cfg = { nEmbd: 8, nExpert: 4, topK: 2, auxCoef: 0.02 };
    const rng = new Random(3);
    const weights = initRouterWeights(cfg, 1, (n) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = rng.normal();
      return a;
    });
    const T = 16;
    const h = new Float32Array(T * 8);
    for (let i = 0; i < h.length; i++) h[i] = rng.normal();
    const d1 = route(h, T, weights, cfg);
    const d2 = route(h, T, weights, { ...cfg, auxCoef: 0.04 });
    expect(d1.auxLoss).toBeGreaterThanOrEqual(0);
    expect(d2.auxLoss).toBeCloseTo(d1.auxLoss * 2, 5);
  });
});
