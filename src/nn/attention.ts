/** Causal multi-head self-attention (forward only; used for demos & routing traces). */
import { matmul, softmaxRows, zeros } from "../moe/math";

export function causalAttention(
  x: Float32Array,
  wQkv: Float32Array,
  wProj: Float32Array,
  T: number,
  C: number,
  nHead: number,
  attnOut?: Float32Array[],
): Float32Array {
  const headDim = C / nHead;
  const qkv = zeros(T * 3 * C);
  matmul(x, wQkv, qkv, T, C, 3 * C);
  const y = zeros(T * C);
  const scale = 1 / Math.sqrt(headDim);

  for (let h = 0; h < nHead; h++) {
    const scores = zeros(T * T);
    for (let t = 0; t < T; t++) {
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          const q = qkv[t * 3 * C + h * headDim + d]!;
          const k = qkv[s * 3 * C + C + h * headDim + d]!;
          dot += q * k;
        }
        scores[t * T + s] = dot * scale;
      }
      for (let s = t + 1; s < T; s++) scores[t * T + s] = -1e9;
    }
    const probs = zeros(T * T);
    softmaxRows(scores, probs, T, T);
    if (attnOut) attnOut[h] = probs.slice();
    for (let t = 0; t < T; t++) {
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let s = 0; s <= t; s++) {
          const v = qkv[s * 3 * C + 2 * C + h * headDim + d]!;
          acc += probs[t * T + s]! * v;
        }
        y[t * C + h * headDim + d] = acc;
      }
    }
  }
  const out = zeros(T * C);
  matmul(y, wProj, out, T, C, C);
  return out;
}
