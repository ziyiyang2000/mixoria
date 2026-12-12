/** Canvas drawing helpers for Mixoria. */

export function drawAssignment(
  canvas: HTMLCanvasElement,
  probs: Float32Array,
  experts: Int32Array,
  T: number,
  E: number,
  topK: number,
  tokens: string[],
): void {
  const ctx = canvas.getContext("2d")!;
  const padL = 36;
  const padT = 16;
  const padR = 12;
  const padB = 28;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cellW = (W - padL - padR) / E;
  const cellH = (H - padT - padB) / Math.max(T, 1);

  for (let t = 0; t < T; t++) {
    for (let e = 0; e < E; e++) {
      const p = probs[t * E + e]!;
      const x = padL + e * cellW;
      const y = padT + t * cellH;
      ctx.fillStyle = `rgba(56, 189, 248, ${0.08 + 0.85 * p})`;
      ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
    }
    for (let k = 0; k < topK; k++) {
      const e = experts[t * topK + k]!;
      const x = padL + e * cellW;
      const y = padT + t * cellH;
      ctx.strokeStyle = k === 0 ? "#34d399" : "#a78bfa";
      ctx.lineWidth = k === 0 ? 2 : 1.2;
      ctx.strokeRect(x + 1.5, y + 1.5, cellW - 3, cellH - 3);
    }
    ctx.fillStyle = "#8a95b5";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "right";
    const label = (tokens[t] ?? "?").replace(/\n/g, "↵").slice(0, 3);
    ctx.fillText(label, padL - 4, padT + t * cellH + cellH * 0.7);
  }
  ctx.fillStyle = "#8a95b5";
  ctx.textAlign = "center";
  ctx.font = "11px Inter, sans-serif";
  for (let e = 0; e < E; e++) {
    ctx.fillText("E" + e, padL + e * cellW + cellW / 2, H - 8);
  }
}

export function drawBars(
  canvas: HTMLCanvasElement,
  values: Float32Array,
  color: string,
  target?: number,
): void {
  const ctx = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const n = values.length;
  const gap = 6;
  const barW = (W - gap * (n + 1)) / n;
  let max = target ?? 0;
  for (let i = 0; i < n; i++) max = Math.max(max, values[i]!);
  max = Math.max(max, 1e-6);
  for (let i = 0; i < n; i++) {
    const h = (values[i]! / max) * (H - 28);
    const x = gap + i * (barW + gap);
    const y = H - 20 - h;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, barW, h);
    ctx.fillStyle = "#8a95b5";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("E" + i, x + barW / 2, H - 6);
    ctx.fillStyle = "#e7ecf8";
    ctx.fillText(values[i]!.toFixed(2), x + barW / 2, y - 4);
  }
  if (target !== undefined) {
    const y = H - 20 - (target / max) * (H - 28);
    ctx.strokeStyle = "rgba(251, 191, 36, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

export function drawLoss(canvas: HTMLCanvasElement, total: number[], ce: number[], aux: number[]): void {
  const ctx = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (total.length < 2) return;
  const pad = 28;
  let max = 0;
  let min = Infinity;
  for (const s of [total, ce, aux]) {
    for (const v of s) {
      max = Math.max(max, v);
      min = Math.min(min, v);
    }
  }
  const span = Math.max(max - min, 1e-6);
  const plot = (arr: number[], color: string, dash: number[]) => {
    ctx.strokeStyle = color;
    ctx.setLineDash(dash);
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = pad + (i / (arr.length - 1)) * (W - pad * 2);
      const y = H - pad - ((arr[i]! - min) / span) * (H - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plot(total, "#34d399", []);
  plot(ce, "#38bdf8", [6, 4]);
  plot(aux, "#a78bfa", [2, 3]);
  ctx.setLineDash([]);
  ctx.fillStyle = "#8a95b5";
  ctx.font = "11px Inter, sans-serif";
  ctx.fillText(max.toFixed(2), 4, pad);
  ctx.fillText(min.toFixed(2), 4, H - pad + 4);
}
