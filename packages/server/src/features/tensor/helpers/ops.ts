import { backend } from "../domain/backend.ts";
import { op, Tensor } from "../domain/tensor.ts";

/** Tensors that are mid-step on the device are computed there. */
const onDev = (...t: Tensor[]) => (t.some((x) => x.dev) ? backend().dev : undefined);

const prod = (s: number[]) => s.reduce((a, b) => a * b, 1);

// ponytail: broadcasting is suffix-only (bias [D] onto [..., D], or scalar). General strides if a model needs it.
const checkBroadcast = (a: Tensor, b: Tensor) => {
  if (b.size > a.size || a.size % b.size || !b.shape.every((d, i) => d === a.shape[a.shape.length - b.shape.length + i])) throw new Error(`cannot broadcast ${b.shape} onto ${a.shape}`);
};

export const add = (a: Tensor, b: Tensor) => {
  checkBroadcast(a, b);
  const d = onDev(a, b);
  if (d) return d.add(a, b);
  const n = b.size,
    out = new Float32Array(a.size),
    k = backend().kernels;
  if (k) k.add(out, a.data, b.data);
  else for (let i = 0; i < out.length; i++) out[i] = a.data[i]! + b.data[i % n]!;
  return op(out, a.shape, [a, b], (g) => {
    if (a.requiresGrad) {
      const ga = a.ensureGrad();
      if (k) k.axpy(ga, g, 1);
      else for (let i = 0; i < g.length; i++) ga[i]! += g[i]!;
    }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      if (k) k.addmod(gb, g);
      else for (let i = 0; i < g.length; i++) gb[i % n]! += g[i]!;
    }
  });
};

export const mul = (a: Tensor, b: Tensor) => {
  checkBroadcast(a, b);
  const d = onDev(a, b);
  if (d) return d.mul(a, b);
  const n = b.size,
    out = new Float32Array(a.size),
    k = backend().kernels;
  if (k) k.mul(out, a.data, b.data);
  else for (let i = 0; i < out.length; i++) out[i] = a.data[i]! * b.data[i % n]!;
  return op(out, a.shape, [a, b], (g) => {
    if (a.requiresGrad) {
      const ga = a.ensureGrad();
      if (k) k.mulga(ga, g, b.data);
      else for (let i = 0; i < g.length; i++) ga[i]! += g[i]! * b.data[i % n]!;
    }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      if (k) k.mulgb(gb, g, a.data);
      else for (let i = 0; i < g.length; i++) gb[i % n]! += g[i]! * a.data[i]!;
    }
  });
};

export const scale = (a: Tensor, s: number) => {
  const d = onDev(a);
  if (d) return d.scale(a, s);
  const k = backend().kernels,
    out = new Float32Array(a.size);
  if (k) k.scale(out, a.data, s);
  else a.data.forEach((x, i) => (out[i] = x * s));
  return op(out, a.shape, [a], (g) => {
    const ga = a.ensureGrad();
    if (k) k.axpy(ga, g, s);
    else for (let i = 0; i < g.length; i++) ga[i]! += g[i]! * s;
  });
};

export const sub = (a: Tensor, b: Tensor) => add(a, scale(b, -1));

export const sum = (a: Tensor) => {
  const d = onDev(a);
  if (d) return d.sum(a);
  const k = backend().kernels;
  let s = 0;
  if (k) s = k.sum(a.data);
  else for (const x of a.data) s += x;
  return op(Float32Array.of(s), [1], [a], (g) => {
    const ga = a.ensureGrad();
    for (let i = 0; i < ga.length; i++) ga[i]! += g[0]!;
  });
};
export const mean = (a: Tensor) => scale(sum(a), 1 / a.size);

export const reshape = (a: Tensor, shape: number[]) =>
  onDev(a)?.reshape(a, shape) ??
  op(a.data, shape, [a], (g) => {
    const ga = a.ensureGrad(),
      k = backend().kernels;
    if (k) k.axpy(ga, g, 1);
    else for (let i = 0; i < g.length; i++) ga[i]! += g[i]!;
  });

const transposeData = (src: Float32Array, batch: number, R: number, C: number) => {
  const out = new Float32Array(src.length);
  for (let b = 0, o = 0; b < batch; b++, o += R * C) for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) out[o + c * R + r] = src[o + r * C + c]!;
  return out;
};

/** Swap the last two dims. */
export const transpose = (a: Tensor) => {
  const d = onDev(a);
  if (d) return d.transpose(a);
  const [R, C] = a.shape.slice(-2) as [number, number],
    batch = a.size / (R * C);
  const k = backend().kernels,
    out = k ? new Float32Array(a.size) : transposeData(a.data, batch, R, C);
  if (k) k.transpose(out, a.data, batch, R, C, false);
  return op(out, [...a.shape.slice(0, -2), C, R], [a], (g) => {
    const ga = a.ensureGrad();
    if (k) return k.transpose(ga, g, batch, C, R, true);
    const t = transposeData(g, batch, C, R);
    for (let i = 0; i < t.length; i++) ga[i]! += t[i]!;
  });
};

/** `out` (+)= a · b, or a · bᵀ with `tb` (b stored [N, K]); `batch` products laid out one after the other. */
const product = (out: Float32Array, a: Float32Array, b: Float32Array, M: number, K: number, N: number, batch: number, tb: boolean, acc: boolean, fp8: boolean) => {
  const be = backend(),
    k = be.kernels;
  if (fp8) k!.matmulBatch(out, fq(a, M, K, 1, 128, 0), fq(b, tb ? N : K, tb ? K : N, 128, 128, 0), M, K, N, false, tb, acc, 1, M * K, K * N, M * N);
  else if (k) k.matmulBatch(out, a, b, M, K, N, false, tb, acc, batch, M * K, K * N, M * N);
  else for (let i = 0; i < batch; i++) be.matmul(out.subarray(i * M * N, (i + 1) * M * N), a.subarray(i * M * K, (i + 1) * M * K), b.subarray(i * K * N, (i + 1) * K * N), M, K, N, false, tb, acc);
};

/** Operand rounded to FP8 with per-tile scales (activations 1x128, weights 128x128, gradients E5M2); a fresh array, recomputed in backward instead of kept. */
const fq = (x: Float32Array, rows: number, cols: number, tr: number, tc: number, fmt: 0 | 1) => {
  const o = new Float32Array(x.length);
  backend().kernels!.fq(o, x, rows, cols, tr, tc, fmt);
  return o;
};

/** Weight matmuls only run in FP8: attention scores and the like stay in f32. */
const inFp8 = (shared: boolean) => !!(backend().fp8 && backend().kernels && shared);

/** Backward of `product`: adds g·bᵀ into `a`'s grad and aᵀ·g into `b`'s (the transposes of both when `tb`). */
const productBack = (g: Float32Array, a: Tensor, b: Tensor, M: number, K: number, N: number, batch: number, tb: boolean, fp8: boolean) => {
  const be = backend(),
    k = be.kernels,
    ga = a.requiresGrad ? a.ensureGrad() : null,
    gb = b.requiresGrad ? b.ensureGrad() : null;
  if (fp8) {
    // both gradient operands tiled along the dim they sum over
    if (ga) k!.matmulBatch(ga, fq(g, M, N, 1, 128, 1), fq(b.data, tb ? N : K, tb ? K : N, 128, 128, 0), M, N, K, false, !tb, true, 1, M * N, K * N, M * K);
    if (gb) {
      const qa = fq(a.data, M, K, 128, 1, 0),
        qg = fq(g, M, N, 128, 1, 1);
      if (tb) k!.matmulBatch(gb, qg, qa, N, M, K, true, false, true, 1, M * N, M * K, K * N);
      else k!.matmulBatch(gb, qa, qg, K, M, N, true, false, true, 1, M * K, M * N, K * N);
    }
    return;
  }
  if (k) {
    if (ga) k.matmulBatch(ga, g, b.data, M, N, K, false, !tb, true, batch, M * N, K * N, M * K);
    if (gb && tb) k.matmulBatch(gb, g, a.data, N, M, K, true, false, true, batch, M * N, M * K, K * N);
    else if (gb) k.matmulBatch(gb, a.data, g, K, M, N, true, false, true, batch, M * K, M * N, K * N);
    return;
  }
  for (let i = 0; i < batch; i++) {
    const gi = g.subarray(i * M * N, (i + 1) * M * N),
      ai = a.data.subarray(i * M * K, (i + 1) * M * K),
      bi = b.data.subarray(i * K * N, (i + 1) * K * N);
    if (ga) be.matmul(ga.subarray(i * M * K, (i + 1) * M * K), gi, bi, M, N, K, false, !tb, true);
    if (gb && tb) be.matmul(gb.subarray(i * K * N, (i + 1) * K * N), gi, ai, N, M, K, true, false, true);
    else if (gb) be.matmul(gb.subarray(i * K * N, (i + 1) * K * N), ai, gi, K, M, N, true, false, true);
  }
};

/** a [..., M, K] x b [K, N] (shared weight) or b [..., K, N] (same batch dims). `tb`: a · bᵀ with a shared b [N, K], without making the transpose. */
export const matmul = (a: Tensor, b: Tensor, tb = false) => {
  const [M, K] = a.shape.slice(-2) as [number, number],
    N = b.shape[b.shape.length - (tb ? 2 : 1)]!;
  if (b.shape[b.shape.length - (tb ? 1 : 2)] !== K || (tb && b.shape.length !== 2)) throw new Error(`matmul ${a.shape} x ${b.shape}`);
  const d = onDev(a, b);
  if (d) return d.matmul(a, b, tb);
  const shared = b.shape.length === 2;
  if (!shared && prod(a.shape.slice(0, -2)) !== prod(b.shape.slice(0, -2))) throw new Error(`matmul batch ${a.shape} x ${b.shape}`);
  const batch = shared ? 1 : a.size / (M * K),
    Mt = shared ? a.size / K : M, // shared: fold batch into rows
    fp8 = inFp8(shared),
    out = new Float32Array((shared ? Mt : batch * M) * N);
  product(out, a.data, b.data, Mt, K, N, batch, tb, false, fp8);
  return op(out, [...a.shape.slice(0, -1), N], [a, b], (g) => productBack(g, a, b, Mt, K, N, batch, tb, fp8));
};

/** Σ as[i] · ws[i] ([M, K] x shared [K, N] each) in one output buffer, instead of a product and a partial sum per term. */
export const matmulSum = (as: Tensor[], ws: Tensor[]) => {
  const d = onDev(...as, ...ws);
  if (d) return d.matmulSum(as, ws);
  const [M, K] = as[0]!.shape as [number, number],
    N = ws[0]!.shape[1]!,
    fp8 = inFp8(true),
    out = new Float32Array(M * N);
  as.forEach((a, i) => product(out, a.data, ws[i]!.data, M, K, N, 1, false, i > 0, fp8));
  return op(out, [M, N], [...as, ...ws], (g) => as.forEach((a, i) => productBack(g, a, ws[i]!, M, K, N, 1, false, fp8)));
};

/** Softmax over the last dim. */
export const softmax = (a: Tensor) => {
  const d = onDev(a);
  if (d) return d.softmax(a);
  const D = a.shape[a.shape.length - 1]!,
    out = new Float32Array(a.size),
    k = backend().kernels;
  if (k) k.softmax(out, a.data, D);
  else
    for (let r = 0; r < a.size; r += D) {
      let m = -Infinity;
      for (let j = 0; j < D; j++) m = Math.max(m, a.data[r + j]!);
      let s = 0;
      for (let j = 0; j < D; j++) s += out[r + j] = Math.exp(a.data[r + j]! - m);
      for (let j = 0; j < D; j++) out[r + j]! /= s;
    }
  return op(out, a.shape, [a], (g) => {
    const ga = a.ensureGrad();
    if (k) return k.softmaxBack(ga, g, out, D);
    for (let r = 0; r < out.length; r += D) {
      let dot = 0;
      for (let j = 0; j < D; j++) dot += g[r + j]! * out[r + j]!;
      for (let j = 0; j < D; j++) ga[r + j]! += out[r + j]! * (g[r + j]! - dot);
    }
  });
};

const C = Math.sqrt(2 / Math.PI);
export const gelu = (a: Tensor) => {
  const d = onDev(a);
  if (d) return d.gelu(a);
  const k = backend().kernels,
    out = new Float32Array(a.size);
  if (k) k.gelu(out, a.data);
  else a.data.forEach((x, i) => (out[i] = 0.5 * x * (1 + Math.tanh(C * (x + 0.044715 * x ** 3)))));
  return op(out, a.shape, [a], (g) => {
    const ga = a.ensureGrad();
    if (k) return k.geluBack(ga, g, a.data);
    for (let i = 0; i < g.length; i++) {
      const x = a.data[i]!,
        t = Math.tanh(C * (x + 0.044715 * x ** 3));
      ga[i]! += g[i]! * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * C * (1 + 3 * 0.044715 * x * x));
    }
  });
};

export const layerNorm = (x: Tensor, gamma: Tensor, beta: Tensor, eps = 1e-5) => {
  const d = onDev(x, gamma, beta);
  if (d) return d.layerNorm(x, gamma, beta, eps);
  const D = x.shape[x.shape.length - 1]!,
    out = new Float32Array(x.size),
    xhat = new Float32Array(x.size),
    inv = new Float32Array(x.size / D);
  const k = backend().kernels;
  if (k) k.layerNorm(out, xhat, inv, x.data, gamma.data, beta.data, D, eps);
  else
    for (let r = 0, row = 0; r < x.size; r += D, row++) {
      let mu = 0,
        v = 0;
      for (let j = 0; j < D; j++) mu += x.data[r + j]!;
      mu /= D;
      for (let j = 0; j < D; j++) v += (x.data[r + j]! - mu) ** 2;
      inv[row] = 1 / Math.sqrt(v / D + eps);
      for (let j = 0; j < D; j++) out[r + j] = (xhat[r + j] = (x.data[r + j]! - mu) * inv[row]!) * gamma.data[j]! + beta.data[j]!;
    }
  return op(out, x.shape, [x, gamma, beta], (g) => {
    const gx = x.requiresGrad ? x.ensureGrad() : null,
      gg = gamma.requiresGrad ? gamma.ensureGrad() : null,
      gb = beta.requiresGrad ? beta.ensureGrad() : null;
    if (k) {
      if (gx) k.layerNormBackX(gx, xhat, inv, g, gamma.data, D);
      if (gg || gb) k.layerNormBackP(gg, gb, xhat, g, D);
      return;
    }
    for (let r = 0, row = 0; r < g.length; r += D, row++) {
      let s1 = 0,
        s2 = 0;
      for (let j = 0; j < D; j++) {
        const dxh = g[r + j]! * gamma.data[j]!;
        s1 += dxh;
        s2 += dxh * xhat[r + j]!;
        if (gg) gg[j]! += g[r + j]! * xhat[r + j]!;
        if (gb) gb[j]! += g[r + j]!;
      }
      if (gx) for (let j = 0; j < D; j++) gx[r + j]! += (inv[row]! / D) * (D * g[r + j]! * gamma.data[j]! - s1 - xhat[r + j]! * s2);
    }
  });
};

/** Rows of `table` [V, D] picked by ids -> [ids.length, D]. */
export const embedding = (table: Tensor, ids: Int32Array) => {
  const d = onDev(table);
  if (d) return d.embedding(table, ids);
  const D = table.shape[1]!,
    out = new Float32Array(ids.length * D),
    k = backend().kernels;
  if (k) k.embedding(out, table.data, ids, D);
  else ids.forEach((id, i) => out.set(table.data.subarray(id * D, (id + 1) * D), i * D));
  return op(out, [ids.length, D], [table], (g) => {
    const gt = table.ensureGrad();
    if (k) return k.embeddingBack(gt, ids, g, D);
    ids.forEach((id, i) => {
      for (let d = 0; d < D; d++) gt[id * D + d]! += g[i * D + d]!;
    });
  });
};

/** Mean cross-entropy of logits [N, V] against target ids. */
export const crossEntropy = (logits: Tensor, targets: Int32Array) => {
  const d = onDev(logits);
  if (d) return d.crossEntropy(logits, targets);
  const V = logits.shape[1]!,
    N = targets.length,
    p = new Float32Array(logits.size),
    k = backend().kernels;
  let loss = 0;
  if (k) loss = k.xent(p, logits.data, targets, V) * N;
  else
    for (let n = 0; n < N; n++) {
      const r = n * V;
      let m = -Infinity;
      for (let j = 0; j < V; j++) m = Math.max(m, logits.data[r + j]!);
      let s = 0;
      for (let j = 0; j < V; j++) s += p[r + j] = Math.exp(logits.data[r + j]! - m);
      for (let j = 0; j < V; j++) p[r + j]! /= s;
      loss -= logits.data[r + targets[n]!]! - m - Math.log(s); // log-sum-exp form: log(p) would be -inf when p underflows
    }
  return op(Float32Array.of(loss / N), [1], [logits], (g) => {
    const gl = logits.ensureGrad();
    if (k) return k.xentBack(gl, p, targets, g[0]! / N, V);
    for (let n = 0; n < N; n++) for (let j = 0; j < V; j++) gl[n * V + j]! += (g[0]! / N) * (p[n * V + j]! - (j === targets[n] ? 1 : 0));
  });
};

/** Cross entropy against a full target distribution (rows of `probs`), for distillation. */
export const softCrossEntropy = (logits: Tensor, target: Tensor) => {
  const d = onDev(logits);
  if (d) return d.softCrossEntropy(logits, target);
  const probs = target.data,
    V = logits.shape[1]!,
    N = logits.shape[0]!,
    p = new Float32Array(logits.size);
  let loss = 0;
  for (let n = 0; n < N; n++) {
    const r = n * V;
    let m = -Infinity;
    for (let j = 0; j < V; j++) m = Math.max(m, logits.data[r + j]!);
    let s = 0;
    for (let j = 0; j < V; j++) s += p[r + j] = Math.exp(logits.data[r + j]! - m);
    for (let j = 0; j < V; j++) {
      p[r + j]! /= s;
      loss -= probs[r + j]! * Math.log(Math.max(p[r + j]!, 1e-30));
    }
  }
  return op(Float32Array.of(loss / N), [1], [logits], (g) => {
    const gl = logits.ensureGrad();
    for (let i = 0; i < gl.length; i++) gl[i]! += (g[0]! / N) * (p[i]! - probs[i]!);
  });
};

let maskT = 0,
  maskSpan = 0,
  mask: Tensor | null = null;
const causalMask = (T: number, span = 0) => {
  if (maskT !== T || maskSpan !== span || !mask) {
    const d = new Float32Array(T * T);
    for (let i = 0; i < T; i++) {
      for (let j = i + 1; j < T; j++) d[i * T + j] = -1e9;
      for (let j = 0; span && j < i - span; j++) d[i * T + j] = -1e9;
    }
    mask = new Tensor(d, [T, T]);
    maskT = T;
    maskSpan = span;
  }
  return mask;
};

/** Causal attention of one head: q, k, v are [B, T, hs]. With the native kernels it is one fused op that never builds the [T, T] scores (O(T) memory, half the work); elsewhere it is the same thing from matmul, softmax and a mask. */
export const attention = (q: Tensor, k: Tensor, v: Tensor, span = 0) => {
  const [B, T, hs] = q.shape as [number, number, number],
    sc = 1 / Math.sqrt(hs),
    kn = backend().kernels;
  const near = span > 0 && span < T - 1 ? span : 0,
    d = onDev(q, k, v);
  // short full windows keep the batched matmul route on the GPU: the table is small. Longer ones run out of memory or slow down on it (its softmax is one thread per row)
  if (d && (near || T > 512)) return d.attention(q, k, v, sc, near);
  // the native kernel has no local form: that case takes the matmul route, table and all
  if (!kn?.attention || !kn.attentionBack || d || near) return matmul(softmax(add(scale(matmul(q, transpose(k)), sc), causalMask(T, near))), v);
  const out = new Float32Array(q.size),
    lse = new Float32Array(B * T);
  kn.attention(out, lse, q.data, k.data, v.data, B, T, hs, sc);
  return op(out, q.shape, [q, k, v], (g) =>
    kn.attentionBack!(q.requiresGrad ? q.ensureGrad() : null, k.requiresGrad ? k.ensureGrad() : null, v.requiresGrad ? v.ensureGrad() : null, g, out, lse, q.data, k.data, v.data, B, T, hs, sc),
  );
};
