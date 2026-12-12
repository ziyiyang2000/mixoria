/** Small linear-algebra helpers used by the MoE transformer (no external deps). */

export function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

export function filled(n: number, v: number): Float32Array {
  const a = new Float32Array(n);
  a.fill(v);
  return a;
}

/** out[M,N] = a[M,K] · b[K,N] */
export function matmul(
  a: Float32Array,
  b: Float32Array,
  out: Float32Array,
  M: number,
  K: number,
  N: number,
): void {
  out.fill(0);
  for (let i = 0; i < M; i++) {
    for (let k = 0; k < K; k++) {
      const aik = a[i * K + k]!;
      if (aik === 0) continue;
      const row = i * N;
      const brow = k * N;
      for (let j = 0; j < N; j++) out[row + j]! += aik * b[brow + j]!;
    }
  }
}

/** Softmax over the last axis of a [T, C] matrix, in-place on `out`. */
export function softmaxRows(x: Float32Array, out: Float32Array, T: number, C: number): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let max = -Infinity;
    for (let c = 0; c < C; c++) max = Math.max(max, x[o + c]!);
    let sum = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(x[o + c]! - max);
      out[o + c] = e;
      sum += e;
    }
    const inv = 1 / sum;
    for (let c = 0; c < C; c++) out[o + c]! *= inv;
  }
}

export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

export function layerNorm(
  x: Float32Array,
  g: Float32Array,
  b: Float32Array,
  out: Float32Array,
  T: number,
  C: number,
): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0;
    for (let c = 0; c < C; c++) mean += x[o + c]!;
    mean /= C;
    let v = 0;
    for (let c = 0; c < C; c++) {
      const d = x[o + c]! - mean;
      v += d * d;
    }
    const rstd = 1 / Math.sqrt(v / C + 1e-5);
    for (let c = 0; c < C; c++) out[o + c] = (x[o + c]! - mean) * rstd * g[c]! + b[c]!;
  }
}

/** Cross-entropy of next-token prediction; returns mean loss. */
export function crossEntropy(logits: Float32Array, targets: number[], T: number, V: number): number {
  let loss = 0;
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let max = -Infinity;
    for (let v = 0; v < V; v++) max = Math.max(max, logits[o + v]!);
    let sum = 0;
    for (let v = 0; v < V; v++) sum += Math.exp(logits[o + v]! - max);
    const tgt = targets[t]!;
    loss += -(logits[o + tgt]! - max - Math.log(sum));
  }
  return loss / T;
}

export function softmaxVec(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  let max = -Infinity;
  for (let i = 0; i < x.length; i++) max = Math.max(max, x[i]!);
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    const e = Math.exp(x[i]! - max);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < x.length; i++) out[i]! *= inv;
  return out;
}
