import { describe, expect, it } from "vitest";
import { createModel, forward, parameterCount, sampleNext } from "../src/nn/model";
import { Random } from "../src/moe/rng";
import { buildVocab, encode, encodeSkipping, CORPORA } from "../src/lm/data";
import { createTrainState, nextWindowStart, trainStep } from "../src/lm/train";
import { moeForward, initExpert } from "../src/nn/experts";
import { initRouterWeights } from "../src/moe/router";
import { loadImbalance } from "../src/moe/router";

describe("Mixoria MoE model", () => {
  const cfg = {
    vocabSize: 20,
    blockSize: 16,
    nLayer: 2,
    nHead: 2,
    nEmbd: 16,
    nExpert: 4,
    topK: 2,
    expertHidden: 32,
    auxCoef: 0.01,
  };

  it("creates a model with the expected parameter footprint", () => {
    const m = createModel(cfg, 1);
    const n = parameterCount(m);
    expect(n).toBeGreaterThan(5_000);
    expect(n).toBeLessThan(200_000);
  });

  it("forward produces finite logits and routing traces", () => {
    const m = createModel(cfg, 2);
    const tokens = [0, 1, 2, 3, 4, 5, 6, 7];
    const targets = [1, 2, 3, 4, 5, 6, 7, 8];
    const tr = forward(m, tokens, targets);
    expect(tr.layers).toHaveLength(2);
    expect(tr.logits.length).toBe(tokens.length * cfg.vocabSize);
    expect(Number.isFinite(tr.ceLoss)).toBe(true);
    expect(Number.isFinite(tr.auxLoss)).toBe(true);
    expect(tr.layers[0]!.moe.decision.experts.length).toBe(tokens.length * cfg.topK);
    expect(tr.layers[0]!.attnMaps).toHaveLength(cfg.nHead);
  });

  it("sampling returns a valid token id", () => {
    const m = createModel(cfg, 3);
    const tr = forward(m, [0, 1, 2, 3]);
    const id = sampleNext(tr.logits, 4, cfg.vocabSize, 1, new Random(9));
    expect(id).toBeGreaterThanOrEqual(0);
    expect(id).toBeLessThan(cfg.vocabSize);
  });

  it("training step runs and keeps losses finite; repeated batch trends down", () => {
    const text = CORPORA.names.text.repeat(3);
    const { stoi, itos } = buildVocab(text);
    const ids = encode(text, stoi);
    const model = createModel(
      {
        vocabSize: itos.length,
        blockSize: 12,
        nLayer: 1,
        nHead: 2,
        nEmbd: 16,
        nExpert: 4,
        topK: 2,
        expertHidden: 32,
        auxCoef: 0.05,
      },
      11,
    );
    const state = createTrainState();
    const block = 12;
    const start = 0;
    const x = ids.slice(start, start + block);
    const y = ids.slice(start + 1, start + block + 1);
    let first = 0;
    let last = 0;
    for (let step = 0; step < 60; step++) {
      const r = trainStep(model, x, y, 0.08, state);
      expect(Number.isFinite(r.ce)).toBe(true);
      expect(Number.isFinite(r.aux)).toBe(true);
      if (step === 0) first = r.ce;
      last = r.ce;
    }
    expect(last).toBeLessThan(first);
    expect(state.lossHistory.length).toBe(60);
  });

  it("moeForward energy vector has one entry per expert", () => {
    const rng = new Random(4);
    const C = 8;
    const H = 16;
    const E = 4;
    const fill = (n: number) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = rng.normal(0, 0.1);
      return a;
    };
    const cfg = { nEmbd: C, nExpert: E, topK: 2, auxCoef: 0.01, hidden: H };
    const block = {
      router: initRouterWeights(cfg, 0.2, fill),
      experts: Array.from({ length: E }, () => initExpert(C, H, fill)),
      cfg,
    };
    const T = 6;
    const x = fill(T * C);
    const r = moeForward(block, x, T);
    expect(r.expertEnergy.length).toBe(E);
    expect(loadImbalance(r.decision.loadFraction)).toBeGreaterThanOrEqual(0);
  });
});

describe("vocabulary encoding", () => {
  it("skips characters outside the vocabulary and counts them", () => {
    const { stoi } = buildVocab("abc ");
    const kept = encodeSkipping("aXb c!", stoi);
    expect(kept.ids).toEqual(encode("ab c", stoi));
    expect(kept.skipped).toBe(2);
    expect(encodeSkipping("ABC", stoi)).toEqual({ ids: [], skipped: 3 });
  });
});

describe("training windows", () => {
  it("advances one token per step and eventually covers every window", () => {
    // Python snippets corpus: 130 characters, block 24, so 105 possible starts.
    const state = createTrainState();
    const starts: number[] = [];
    for (let s = 0; s < 105; s++) starts.push(nextWindowStart(state, 130, 24));
    expect(starts.slice(0, 4)).toEqual([0, 1, 2, 3]);
    expect(new Set(starts).size).toBe(105);
    expect(nextWindowStart(state, 130, 24)).toBe(0);
  });
});
