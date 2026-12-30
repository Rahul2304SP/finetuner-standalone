// The shape of a model built from nothing, for any number of parameters, and what hardware training it takes.
// The browser and the server both use this file; the trainer is handed the finished shape, so it lives here only.

// the five sizes the program has always had: hidden size, layers, heads, inner size
export const PRESETS = { tiny: [128, 4, 4, 512], s50: [512, 8, 8, 2048], s125: [768, 12, 12, 3072], s350: [1024, 24, 16, 4096], s1b: [1536, 36, 24, 6144] };

export const SMALLEST = 100_000, LARGEST = 100e12;
const UNITS = { k: 1e3, m: 1e6, b: 1e9, t: 1e12 };

// "500M", "7B", "1 T", "1.5 trillion" -> a number of parameters, or null
export function parseSize(text) {
  const m = /^\s*(\d+(?:\.\d+)?)\s*(k|thousand|m|mn|million|b|bn|billion|t|tn|trillion)?\s*(?:param\w*)?\s*$/i.exec(String(text).replace(/,/g, ""));
  if (!m) return null;
  const n = Math.round(Number(m[1]) * (m[2] ? UNITS[m[2][0].toLowerCase()] : 1));
  return n >= SMALLEST && n <= LARGEST ? n : null;
}
export function sayParams(n) {
  for (const [unit, size] of [["T", 1e12], ["B", 1e9], ["M", 1e6], ["K", 1e3]]) if (n >= size * 0.995) return `${Number((n / size).toPrecision(3))}${unit}`;
  return String(n);
}

// known-good shapes to read between, on a logarithmic scale. dense: [parameters, hidden]
const DENSE = [[1e5, 64], [4e6, 128], [5e7, 512], [1.25e8, 768], [3.5e8, 1024], [1e9, 1536], [3e9, 2560], [7e9, 4096], [1.3e10, 5120], [7e10, 8192], [4e11, 16384], [1e12, 20480], [1e13, 40960], [1e14, 81920]];
// mixture of experts: [parameters, hidden, experts, experts used per token, inner size of one expert]
const MOE = [[1e5, 64, 4, 2, 128], [1e8, 512, 8, 2, 512], [1e9, 1024, 8, 2, 1024], [1e10, 2048, 32, 4, 1024], [3e10, 2048, 128, 8, 768], [2.35e11, 4096, 128, 8, 1536], [1e12, 5120, 256, 8, 1536],
  [1e13, 8192, 384, 8, 2048], [1e14, 10240, 512, 16, 2048]];
export const MOE_FROM = 2e10; // "auto" builds a mixture of experts from this size up, as the large models of today are

function between(table, n) {
  let i = 1;
  while (i < table.length - 1 && table[i][0] < n) i++;
  const [a, b] = [table[i - 1], table[i]];
  const t = Math.max(0, Math.min(1, Math.log(n / a[0]) / Math.log(b[0] / a[0])));
  return a.slice(1).map((v, k) => Math.exp(Math.log(v) * (1 - t) + Math.log(b[k + 1]) * t));
}
const multiple = (v, of) => Math.max(of, Math.round(v / of) * of);
const headsFor = (hidden) => Math.max(1, Math.round(hidden / (hidden >= 2048 ? 128 : 64)));
const roundHidden = (h) => multiple(h, h >= 2048 ? 128 : 64);

// parameters in one layer, then in the whole model (the input and output tables are one and the same)
export function layerParams(s) {
  const h = s.hidden, attention = 4 * h * h;
  if (s.kind === "moe") return attention + 2 * (h / s.heads) + s.experts * h + 3 * s.experts * h * s.expertInter + 2 * h;
  return attention + 3 * h * s.inter + 2 * h;
}
export const countParams = (s, vocab) => vocab * s.hidden + s.layers * layerParams(s) + s.hidden;

// target: how many parameters. own: anything the owner fixed by hand (0 = work it out)
export function shapeFor(target, vocab, { kind = "auto", hidden = 0, layers = 0, heads = 0, experts = 0 } = {}) {
  const moe = kind === "moe" || (kind === "auto" && (experts > 0 || target >= MOE_FROM));
  let [h, e, k, ei] = moe ? between(MOE, target) : [...between(DENSE, target), 0, 0, 0];
  h = hidden || roundHidden(h);
  // a small model with a large vocabulary: the word table alone must not be most of it
  while (!hidden && h > 64 && vocab * h > target * 0.6) h = roundHidden(h / 2);
  const n = heads || headsFor(h);
  if (h % n) throw new Error(`the hidden size (${h}) must divide evenly by the number of heads (${n})`);
  const shape = { kind: moe ? "moe" : "dense", hidden: h, heads: n, layers: 1, inter: multiple((8 / 3) * h, h >= 1024 ? 256 : 64), experts: 0, perToken: 0, expertInter: 0 };
  if (moe) {
    shape.experts = experts || multiple(e, 4);
    shape.perToken = Math.max(1, Math.min(shape.experts, Math.round(k)));
    shape.expertInter = multiple(ei, ei >= 512 ? 256 : 64);
  }
  shape.layers = layers || Math.max(1, Math.round((target - vocab * h - h) / layerParams(shape)));
  return shape;
}
// the form in which the trainer takes a shape: kind,hidden,layers,heads,inter,experts,perToken,expertInter
export const shapeText = (s) => [s.kind, s.hidden, s.layers, s.heads, s.inter, s.experts, s.perToken, s.expertInter].join(",");

export function presetShape(name) {
  const [hidden, layers, heads, inter] = PRESETS[name] || PRESETS.s50;
  return { kind: "dense", hidden, layers, heads, inter, experts: 0, perToken: 0, expertInter: 0 };
}

// the settings of a from-scratch run -> { shape, params, custom }
export function modelOf(p) {
  const vocab = Number(p.vocab) || 32000;
  if (p.size !== "custom") {
    const shape = presetShape(p.size);
    return { shape, params: countParams(shape, vocab), custom: false };
  }
  const target = parseSize(p.params);
  if (!target) throw new Error(`give the model size as a number of parameters, like 500M, 7B or 1T (between ${sayParams(SMALLEST)} and ${sayParams(LARGEST)})`);
  const shape = shapeFor(target, vocab, { kind: p.kind, hidden: Number(p.hidden) || 0, layers: Number(p.layers) || 0, heads: Number(p.heads) || 0, experts: Number(p.experts) || 0 });
  return { shape, params: countParams(shape, vocab), custom: true };
}

// ---------------------------------------------------------------- hardware
// "full" keeps the weights and the optimiser's figures in 32-bit; "half" in 16-bit, which takes half the memory
export const precisionFor = (params, asked = "auto") => (asked === "full" || asked === "half" ? asked : params >= 1e10 ? "half" : "full");
const BYTES = { full: 16, half: 8 }; // per parameter: weights, gradients and the two figures AdamW keeps for each

// what one window of text takes on a card while it is being learned, in bytes
function windowBytes(shape, vocab, ctx, saving) {
  const kept = 2 * ctx * shape.hidden * shape.layers * (saving ? 1 : 4); // what every layer holds on to for the way back
  return kept + ctx * vocab * 6; // and the scores for every word, at the end
}
const USABLE = 0.92, SPARE = 1.5e9;

// largest batch up to `want` whose windows take no more than a fifth of the card
export function batchFor(shape, vocab, ctx, want, cardGB, saving) {
  return Math.max(1, Math.min(want, Math.floor((cardGB * 1e9 * 0.2) / windowBytes(shape, vocab, ctx, saving))));
}

// how many cards of this size training takes -> { cards, batch, saving } (cards is Infinity when it cannot be split that far)
// "saving": activation checkpointing, which works some things out twice to hold far less on the card
export function cardsNeeded(model, { cardGB, vocab = 32000, ctx = 1024, batch = 32, precision = "auto" }) {
  const { shape, params } = model, bytes = BYTES[precisionFor(params, precision)];
  // left to itself, a card that cannot hold the 32-bit figures takes 16-bit ones (the trainer does the same)
  if (precision === "auto" && bytes === BYTES.full) {
    const full = cardsNeeded(model, { cardGB, vocab, ctx, batch, precision: "full" });
    const half = full.cards > 1 ? cardsNeeded(model, { cardGB, vocab, ctx, batch, precision: "half" }) : full;
    return half.cards === 1 ? half : full;
  }
  const room = cardGB * 1e9 * USABLE - SPARE;
  for (const saving of params >= 2e9 ? [true] : [false, true]) {
    const b = Math.min(batchFor(shape, vocab, ctx, batch, cardGB, saving), Math.floor((room - params * bytes) / windowBytes(shape, vocab, ctx, saving)));
    if (b >= Math.min(batch, 4)) return { cards: 1, batch: b, saving };
  }
  // across several cards each holds its share, plus the one layer it is working on in full
  const each = batchFor(shape, vocab, ctx, batch, cardGB, true);
  const free = room - layerParams(shape) * (bytes === 16 ? 6 : 4) - each * windowBytes(shape, vocab, ctx, true);
  return { cards: free > room * 0.1 ? Math.max(2, Math.ceil((params * bytes) / free)) : Infinity, batch: each, saving: true };
}

// the biggest model one card of this size can train, roughly
export function largestOn(cardGB, { vocab = 32000, ctx = 1024, batch = 4, precision = "half" } = {}) {
  let lo = SMALLEST, hi = 2e11;
  for (let i = 0; i < 40; i++) {
    const mid = Math.sqrt(lo * hi), shape = shapeFor(mid, vocab, { kind: "dense" });
    if (cardsNeeded({ shape, params: countParams(shape, vocab) }, { cardGB, vocab, ctx, batch, precision }).cards === 1) lo = mid; else hi = mid;
  }
  return lo;
}

// disk a rented machine needs: the saves (three are kept) and the finished weights
export const diskGBFor = (model, precision = "auto") => Math.max(120, Math.ceil((model.params * BYTES[precisionFor(model.params, precision)] * 2.6) / 1e9 + 60));

// cards as Vast rents them: up to 8 in one machine. -> the cheapest kind of machine that holds the model, or null
export function rentalFor(model, opts) {
  for (const cardGB of [24, 32, 48, 80]) if (cardsNeeded(model, { ...opts, cardGB }).cards === 1) return { cardGB, cards: 1 };
  for (const cardGB of [24, 48, 80, 180]) {
    const need = cardsNeeded(model, { ...opts, cardGB }).cards;
    if (need <= 8) return { cardGB, cards: need <= 2 ? 2 : need <= 4 ? 4 : 8 };
  }
  return null;
}
