import "./style.css";
import { CORPORA, buildVocab, encode, encodeSkipping, decode, type CorpusId } from "./lm/data";
import {
  createModel,
  forward,
  parameterCount,
  sampleNext,
  type MixoriaModel,
  type ForwardTrace,
} from "./nn/model";
import { createTrainState, nextWindowStart, trainStep, type TrainState } from "./lm/train";
import { loadImbalance } from "./moe/router";
import { Random } from "./moe/rng";
import { applyLang, t, type Lang } from "./ui/i18n";
import { drawAssignment, drawBars, drawLoss } from "./ui/draw";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const state = {
  lang: "en" as Lang,
  corpus: "stories" as CorpusId,
  model: null as MixoriaModel | null,
  stoi: new Map<string, number>(),
  itos: [] as string[],
  trace: null as ForwardTrace | null,
  train: createTrainState() as TrainState,
  layer: 0,
  promptNote: null as null | { skipped: number; tooShort: boolean },
  genNote: null as null | { skipped: number; fallback: boolean },
};

function showNote(id: string, text: string) {
  const el = $(id);
  el.textContent = text;
  el.hidden = text.length === 0;
}

function skippedText(skipped: number): string {
  return t(state.lang, "skippedChars").replace("{n}", String(skipped));
}

function renderPromptNote() {
  const n = state.promptNote;
  if (!n) return showNote("prompt-note", "");
  const text = n.tooShort
    ? `${skippedText(n.skipped)} ${t(state.lang, "skippedTooShort")}`
    : skippedText(n.skipped);
  showNote("prompt-note", text);
}

function renderGenNote() {
  const n = state.genNote;
  if (!n) return showNote("gen-note", "");
  const parts = [skippedText(n.skipped)];
  if (n.fallback) parts.push(t(state.lang, "skippedFallback"));
  showNote("gen-note", parts.join(" "));
}

function showTab(name: string) {
  document
    .querySelectorAll<HTMLElement>(".tab")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const v of ["route", "train", "generate"]) {
    $(`view-${v}`).classList.toggle("hidden", v !== name);
  }
}
document.querySelectorAll<HTMLElement>(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab!)));

function bindSlider(id: string, outId: string, fmt: (n: number) => string) {
  const el = $<HTMLInputElement>(id);
  const out = $<HTMLOutputElement>(outId);
  const sync = () => (out.textContent = fmt(Number(el.value)));
  el.addEventListener("input", sync);
  sync();
  return el;
}

const nExpertEl = bindSlider("n-expert", "n-expert-val", (n) => String(n));
const topkEl = bindSlider("topk", "topk-val", (n) => String(n));
const auxEl = bindSlider("aux", "aux-val", (n) => n.toFixed(3));
const stepsEl = bindSlider("train-steps", "train-steps-val", (n) => String(n));
const lrEl = bindSlider("lr", "lr-val", (n) => n.toFixed(3));
const tempEl = bindSlider("temp", "temp-val", (n) => n.toFixed(2));
const genLenEl = bindSlider("gen-len", "gen-len-val", (n) => String(n));

function currentText(): string {
  return CORPORA[state.corpus].text;
}

function rebuildModel() {
  const text = currentText();
  const { stoi, itos } = buildVocab(text);
  state.stoi = stoi;
  state.itos = itos;
  const nExpert = Number(nExpertEl.value);
  const topK = Math.min(Number(topkEl.value), nExpert);
  topkEl.max = String(nExpert);
  if (Number(topkEl.value) > nExpert) topkEl.value = String(nExpert);
  state.model = createModel(
    {
      vocabSize: itos.length,
      blockSize: 48,
      nLayer: 2,
      nHead: 2,
      nEmbd: 32,
      nExpert,
      topK,
      expertHidden: 64,
      auxCoef: Number(auxEl.value),
    },
    42,
  );
  state.train = createTrainState();
  state.genNote = null;
  renderGenNote();
  const layerSel = $<HTMLSelectElement>("layer");
  layerSel.innerHTML = "";
  for (let L = 0; L < state.model.cfg.nLayer; L++) {
    const o = document.createElement("option");
    o.value = String(L);
    o.textContent = String(L);
    layerSel.appendChild(o);
  }
  state.layer = 0;
  // A rebuilt model starts from scratch, so drop the previous model's loss
  // curve, training metrics and generated text.
  $("gen-output").textContent = "";
  renderLoss();
  $("prompt").textContent = "";
  ($("prompt") as HTMLTextAreaElement).value = text.trim().slice(0, 120);
  ($("gen-prompt") as HTMLTextAreaElement).value = text.trim().slice(0, 40);
  $("status").textContent = `${t(state.lang, "params")}: ${parameterCount(state.model).toLocaleString()}`;
  runForward();
}

function runForward() {
  if (!state.model) return;
  const raw = ($("prompt") as HTMLTextAreaElement).value;
  const { ids, skipped } = encodeSkipping(raw.slice(0, state.model.cfg.blockSize), state.stoi);
  if (ids.length < 2) {
    state.promptNote = skipped > 0 ? { skipped, tooShort: true } : null;
    renderPromptNote();
    return;
  }
  state.promptNote = skipped > 0 ? { skipped, tooShort: false } : null;
  renderPromptNote();
  const x = ids.slice(0, Math.min(ids.length, state.model.cfg.blockSize));
  const y = x.slice(1).concat(x[x.length - 1]!);
  state.trace = forward(state.model, x, y.slice(0, x.length));
  renderRoute();
}

function renderRoute() {
  if (!state.trace || !state.model) return;
  state.layer = Number(($("layer") as HTMLSelectElement).value);
  const layer = state.trace.layers[state.layer]!;
  const d = layer.moe.decision;
  const chars = state.trace.tokens.map((id) => state.itos[id] ?? "?");
  drawAssignment($("assign") as HTMLCanvasElement, d.probs, d.experts, d.T, d.E, d.topK, chars);
  drawBars($("util") as HTMLCanvasElement, d.loadFraction, "rgba(52, 211, 153, 0.85)", 1 / d.E);
  drawBars($("energy") as HTMLCanvasElement, layer.moe.expertEnergy, "rgba(167, 139, 250, 0.85)");
  const imbalance = loadImbalance(d.loadFraction);
  $("metrics").innerHTML = `
    <dt data-i18n="entropy">${t(state.lang, "entropy")}</dt><dd>${d.entropy.toFixed(3)} nats</dd>
    <dt data-i18n="imbalance">${t(state.lang, "imbalance")}</dt><dd>${imbalance.toFixed(3)}</dd>
    <dt data-i18n="auxLoss">${t(state.lang, "auxLoss")}</dt><dd>${state.trace.auxLoss.toFixed(4)}</dd>
    <dt data-i18n="ceLoss">${t(state.lang, "ceLoss")}</dt><dd>${state.trace.ceLoss.toFixed(4)}</dd>
    <dt data-i18n="params">${t(state.lang, "params")}</dt><dd>${parameterCount(state.model).toLocaleString()}</dd>
  `;
}

function renderLoss() {
  drawLoss(
    $("loss") as HTMLCanvasElement,
    state.train.lossHistory,
    state.train.ceHistory,
    state.train.auxHistory,
  );
  const last = state.train.lossHistory.at(-1);
  const lastCe = state.train.ceHistory.at(-1);
  const lastAux = state.train.auxHistory.at(-1);
  const lastImb = state.train.imbalanceHistory.at(-1);
  $("train-metrics").innerHTML =
    last === undefined
      ? ""
      : `<dt>step</dt><dd>${state.train.step}</dd>
       <dt>total</dt><dd>${last.toFixed(4)}</dd>
       <dt>CE</dt><dd>${lastCe!.toFixed(4)}</dd>
       <dt>aux</dt><dd>${lastAux!.toFixed(4)}</dd>
       <dt>CV</dt><dd>${lastImb!.toFixed(3)}</dd>`;
}

$("corpus").onchange = () => {
  state.corpus = ($("corpus") as HTMLSelectElement).value as CorpusId;
  rebuildModel();
};
$("rebuild").onclick = () => rebuildModel();
$("forward").onclick = () => runForward();
$("layer").onchange = () => renderRoute();
$("train").onclick = () => {
  if (!state.model) return;
  const text = currentText();
  const ids = encode(text, state.stoi);
  const block = Math.min(24, state.model.cfg.blockSize);
  const steps = Number(stepsEl.value);
  const lr = Number(lrEl.value);
  for (let s = 0; s < steps; s++) {
    const start = nextWindowStart(state.train, ids.length, block);
    const x = ids.slice(start, start + block);
    const y = ids.slice(start + 1, start + block + 1);
    if (x.length < 2) continue;
    trainStep(state.model, x, y.slice(0, x.length), lr, state.train);
  }
  renderLoss();
  runForward();
};
$("generate").onclick = () => {
  if (!state.model) return;
  const raw = ($("gen-prompt") as HTMLTextAreaElement).value;
  const encoded = encodeSkipping(raw, state.stoi);
  const ids = encoded.ids;
  const fallback = ids.length === 0 && encoded.skipped > 0;
  if (ids.length === 0) ids.push(0);
  state.genNote = encoded.skipped > 0 ? { skipped: encoded.skipped, fallback } : null;
  renderGenNote();
  const rng = new Random(Date.now() % 100000);
  const maxNew = Number(genLenEl.value);
  const temp = Number(tempEl.value);
  for (let i = 0; i < maxNew; i++) {
    const ctx = ids.slice(-state.model.cfg.blockSize);
    const tr = forward(state.model, ctx);
    const next = sampleNext(tr.logits, ctx.length, state.model.cfg.vocabSize, temp, rng);
    ids.push(next);
  }
  $("gen-output").textContent = decode(ids, state.itos);
};

$("lang").onclick = () => {
  state.lang = state.lang === "en" ? "zh" : "en";
  $("lang").textContent = state.lang === "en" ? "中文" : "EN";
  applyLang(state.lang);
  // refresh corpus option labels
  for (const opt of Array.from(($("corpus") as HTMLSelectElement).options)) {
    const id = opt.value as CorpusId;
    opt.textContent = state.lang === "zh" ? CORPORA[id].zh : CORPORA[id].en;
  }
  renderRoute();
  renderPromptNote();
  renderGenNote();
};

applyLang(state.lang);
rebuildModel();
renderLoss();
