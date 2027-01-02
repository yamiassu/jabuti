import { type GPT, getGrads, setGrads } from "../../model/index.ts";
import { bench } from "../../bench/index.ts";
import { idleSeconds } from "./idle.ts";
import { add, backend, checkpoint, crossEntropy, noGrad, scale, softCrossEntropy, softmax, Tensor } from "../../tensor/index.ts";
import type { Batch } from "../domain/batch.ts";
import type { AdamW, NesterovSGD } from "../helpers/optimizer.ts";

/** Learn from a bigger model: loss = alpha * CE(labels) + (1-alpha) * T^2 * CE(student/T, softmax(teacher/T)). */
export interface Distill {
  teacher: GPT;
  alpha: number;
  temp: number;
}

/** The teacher's final states for a batch, computed in its own device pass so nothing else of it stays in memory. */
const teacherStates = (teacher: GPT, b: Batch) =>
  noGrad(() => {
    const dev = backend().dev;
    dev?.begin(teacher.params.map((p) => p.t));
    try {
      const h = teacher.hidden(b.x, b.B, b.T);
      return new Tensor(h.data, h.shape);
    } finally {
      dev?.end();
    }
  });

/** T^2 * CE(student/T, softmax(teacher/T)) for the rows `ids` of the teacher's states `th`. */
const softLoss = (lg: Tensor, kd: Distill, th: Tensor, ids: Int32Array) => {
  const probs = noGrad(() => softmax(scale(kd.teacher.logitsRows(th, ids), 1 / kd.temp)));
  return scale(softCrossEntropy(scale(lg, 1 / kd.temp), probs), kd.temp ** 2);
};

/** floats of logits alive at once before the loss is sliced: 128 MiB, three times that with the softmax and the gradient */
const LOGITS_CAP = 2 ** 25;

/** Rows of logits the loss is computed over at a time: the setting, else what keeps [rows, vocab] under `LOGITS_CAP`. */
export const lossRows = (cfg: GPT["cfg"]) => cfg.lossChunk || Math.max(64, Math.floor(LOGITS_CAP / cfg.vocab));

/** The loss with only `rows` rows of logits alive at a time: each slice is computed, reduced to a scalar and dropped, then recomputed alone in backward. Same value as the whole-batch loss (distillation included). */
const chunkedLoss = (model: GPT, b: Batch, kd: Distill | undefined, rows: number, th?: Tensor) => {
  const N = b.B * b.T,
    h = model.hidden(b.x, b.B, b.T),
    // equal slices when N allows: the device pool only reuses a buffer of the exact size, so an odd last slice costs a second set
    step = Math.ceil(N / Math.ceil(N / rows));
  let total: Tensor | null = null;
  for (let s = 0; s < N; s += step) {
    const e = Math.min(N, s + step),
      ids = Int32Array.from({ length: e - s }, (_, i) => s + i),
      w = (e - s) / N;
    const part = checkpoint((hx) => {
      const lg = model.logitsRows(hx, ids),
        hard = crossEntropy(lg, b.y.subarray(s, e));
      if (!kd) return scale(hard, w);
      return scale(add(scale(hard, kd.alpha), scale(softLoss(lg, kd, th!, ids), 1 - kd.alpha)), w);
    }, h);
    total = total ? add(total, part) : part;
  }
  return total!;
};

/** Mean loss over `batches` without learning from them, a slice of logits at a time. */
export const evalLoss = (model: GPT, batches: Batch[]) =>
  noGrad(() => {
    let sum = 0,
      tokens = 0;
    const dev = backend().dev; // on the device like a training step: the host path copies every operand both ways
    for (const b of batches) {
      dev?.begin(model.params.map((p) => p.t));
      try {
        const h = model.hidden(b.x, b.B, b.T),
          N = b.B * b.T,
          rows = model.cfg.lossChunk || 1024;
        for (let s = 0; s < N; s += rows) {
          const e = Math.min(N, s + rows);
          sum +=
            crossEntropy(
              model.logitsRows(
                h,
                Int32Array.from({ length: e - s }, (_, i) => s + i),
              ),
              b.y.subarray(s, e),
            ).data[0]! *
            (e - s);
        }
        tokens += N;
      } finally {
        dev?.end(); // per batch, so one batch's activations are all that exist at once
      }
    }
    return sum / tokens;
  });

/** Forward + backward on one batch. Workers call this and ship the flat grads.
 *  With `cfg.microBatch` the batch runs in slices and the slices' gradients are averaged (same result as one pass, much less memory). */
/** The next leaner way to run a step, cheapest slowdown first: fewer sequences per pass, then recomputing blocks, then single heads. Changes `cfg`; false when there is nothing left to give up. */
export const leaner = (cfg: GPT["cfg"], B: number) => {
  const m = cfg.microBatch || B;
  if (m > 1) cfg.microBatch = Math.ceil(m / 2);
  else if (!cfg.checkpoint && !cfg.moe) cfg.checkpoint = true;
  else if (!cfg.headCheckpoint || !cfg.lossChunk) {
    cfg.headCheckpoint = true;
    cfg.lossChunk = Math.min(1024, lossRows(cfg));
  } else if (cfg.lossChunk > 64) cfg.lossChunk = Math.ceil(cfg.lossChunk / 2);
  else return false;
  return true;
};

/** How far safe mode has stepped down, for the run card. */
export const memoryMode = (cfg: GPT["cfg"]) =>
  [cfg.microBatch ? `${cfg.microBatch} sequence(s) per pass` : "", cfg.checkpoint ? "block recompute" : "", cfg.headCheckpoint ? "head recompute" : ""].filter(Boolean).join(", ");

const outOfMemory = (e: unknown) => /out of memory|CUDA alloc failed/i.test(String((e as Error)?.message ?? e));

type Settings = Pick<GPT["cfg"], "microBatch" | "checkpoint" | "headCheckpoint" | "lossChunk">;
const settings = ({ microBatch, checkpoint, headCheckpoint, lossChunk }: GPT["cfg"]): Settings => ({ microBatch, checkpoint, headCheckpoint, lossChunk });

export const IDLE_AFTER = 600; // seconds without input

export const PROBE_STEPS = 200,
  PROBE_MAX = 3200,
  SWING = 512 * 2 ** 20;

/**
 * When safe mode tries faster settings again, and what it does when other programs take or free GPU memory.
 * - now and then: after `wait` steps without trouble, one level up; if that does not fit, the wait doubles (200, 400, ... 3200 steps).
 * - others suddenly take more: the buffer pool is given back, so the next allocations are checked against what is really left.
 * - greedy mode, others suddenly free memory: straight back to the fastest settings; steps that do not fit step down again.
 */
export class Recovery {
  /** settings stepped down from, the fastest first */
  readonly above: Settings[] = [];
  wait = PROBE_STEPS;
  private calm = 0;
  private probing = false;
  private avg?: number;

  /** Call before each step with the free device memory (undefined: unknown). True when the buffer pool should be given back. */
  before(cfg: GPT["cfg"], free?: number) {
    if (free !== undefined) {
      if (this.avg === undefined)
        this.avg = free; // first reading at these settings
      else if (this.avg - free > SWING) {
        this.forget();
        return true;
      } // others took memory
      else if (cfg.greedyMemory && free - this.avg > SWING && this.above.length) {
        Object.assign(cfg, this.above[0]);
        this.above.length = 0;
        this.calm = 0;
        this.probing = false;
        this.forget();
      } // others freed memory
      else this.avg = free - this.avg > SWING ? free : this.avg * 0.9 + free * 0.1;
    }
    if (this.above.length && ++this.calm > this.wait) {
      Object.assign(cfg, this.above.pop());
      this.calm = 0;
      this.probing = true;
      this.forget();
    }
    return false;
  }
  /** forget what was stepped down from: the settings were replaced from outside */
  reset() {
    this.above.length = 0;
    this.calm = 0;
    this.probing = false;
    this.wait = PROBE_STEPS;
    this.forget();
  }
  /** our own memory use is about to change, so the next reading starts a new baseline: only others may move it after that */
  private forget() {
    this.avg = undefined;
  }
  /** a step ran out of memory and `cfg` went one level down from `from` */
  steppedDown(from: Settings) {
    this.above.push(from);
    if (this.probing) this.wait = Math.min(PROBE_MAX, this.wait * 2);
    this.probing = false;
    this.calm = 0;
    this.forget();
  }
  /** a step fit */
  fit() {
    if (this.probing) {
      this.probing = false;
      this.wait = PROBE_STEPS;
    }
  }
}

const recoveries = new WeakMap<GPT, Recovery>();
const lean = new WeakMap<GPT, Settings>(),
  idling = new WeakSet<GPT>();

/** Idle mode: after `IDLE_AFTER` s without input take the fast settings, on the next input go back to the lean ones the run started with. True when the settings changed. */
const idleMode = (model: GPT, rec: Recovery) => {
  const cfg = model.cfg,
    base = lean.get(model) ?? (lean.set(model, settings(cfg)), lean.get(model)!),
    s = idleSeconds(),
    fast = s !== undefined && s >= IDLE_AFTER,
    on = cfg.idleFast!;
  if (fast === idling.has(model)) return false;
  if (fast) idling.add(model);
  else idling.delete(model);
  Object.assign(cfg, fast ? { microBatch: on.microBatch || undefined, checkpoint: on.checkpoint || undefined, headCheckpoint: undefined, lossChunk: undefined } : base);
  rec.reset();
  return true;
};

/** Gradients of one batch. In safe mode a step that runs out of memory is retried leaner; the model keeps the setting until `Recovery` tries a faster one. */
export const computeGrads = (model: GPT, b: Batch, kd?: Distill) => {
  if (!model.cfg.safeMemory) return accumulate(model, b, kd);
  let rec = recoveries.get(model);
  const first = !rec; // before the first step the buffer pool is empty, so free memory then is no baseline
  if (!rec) recoveries.set(model, (rec = new Recovery()));
  const dev = backend().dev;
  if (model.cfg.idleMemory && idleMode(model, rec)) dev?.trim?.(); // to or from the fast settings: the pool is the wrong size now
  if (rec.before(model.cfg, first ? undefined : dev?.free?.())) dev!.trim?.();
  for (;;) {
    try {
      const r = accumulate(model, b, kd);
      rec.fit();
      return r;
    } catch (e) {
      if (!outOfMemory(e)) throw e;
      const from = settings(model.cfg);
      if (!leaner(model.cfg, b.B)) throw new Error(`out of memory even with the leanest settings (${memoryMode(model.cfg)}): shorten the window or use a smaller model. ${(e as Error).message}`);
      rec.steppedDown(from);
    }
  }
};

const accumulate = (model: GPT, b: Batch, kd?: Distill) => {
  const m = model.cfg.microBatch;
  if (!m || m >= b.B) return gradsOnce(model, b, kd);
  let grads: Float32Array | undefined,
    loss = 0;
  for (let i = 0; i < b.B; i += m) {
    const n = Math.min(m, b.B - i),
      w = n / b.B,
      r = gradsOnce(model, { x: b.x.subarray(i * b.T, (i + n) * b.T), y: b.y.subarray(i * b.T, (i + n) * b.T), B: n, T: b.T }, kd);
    if (!grads) grads = new Float32Array(r.grads.length);
    for (let j = 0; j < grads.length; j++) grads[j]! += r.grads[j]! * w;
    loss += r.loss * w;
  }
  return { loss, grads: grads! };
};

const gradsOnce = (model: GPT, b: Batch, kd?: Distill) => {
  model.params.forEach((p) => p.t.zeroGrad());
  const dev = backend().dev,
    th = kd ? teacherStates(kd.teacher, b) : undefined,
    held = model.params.map((p) => p.t);
  // the student pass also needs the teacher's states and output head on the device
  if (th) held.push(th, kd!.teacher.params.find((p) => p.name === "wte")!.t);
  dev?.begin(held);
  let value: number,
    ce = NaN; // ce: the loss without the MoE balance term, which is what gets reported
  try {
    const loss = bench.span("forward", () => {
      const rows = lossRows(model.cfg);
      if (b.B * b.T > rows) {
        // the output head one slice at a time; the MoE balance term is added on top, scaled like the hard loss
        const part = chunkedLoss(model, b, kd, rows, th),
          bal = model.aux ? scale(model.aux, (model.cfg.moe!.aux ?? 0.01) * (kd ? kd.alpha : 1)) : null;
        if (bal) ce = part.data[0]!;
        return bal ? add(part, bal) : part;
      }
      const logits = model.forward(b.x, b.B, b.T),
        hard = crossEntropy(logits, b.y);
      if (model.aux) ce = hard.data[0]!;
      const total = model.aux ? add(hard, scale(model.aux, model.cfg.moe!.aux ?? 0.01)) : hard; // MoE: keep the experts evenly used
      if (!kd) return total;
      const ids = Int32Array.from({ length: b.B * b.T }, (_, i) => i);
      return add(scale(total, kd.alpha), scale(softLoss(logits, kd, th!, ids), 1 - kd.alpha));
    });
    bench.span("backward", () => loss.backward());
    bench.count("tokens", b.B * b.T);
    value = model.aux ? ce : loss.data[0]!;
  } finally {
    dev?.end();
  } // copies the grads back
  return { loss: value, grads: getGrads(model) };
};

/** Apply (possibly averaged) flat grads with the optimizer. The coordinator calls this. */
export const applyGrads = (model: GPT, opt: AdamW, grads: Float32Array, lr?: number) => {
  setGrads(model, grads);
  return bench.span("optimizer", () =>
    opt.step(
      model.params.map((p) => p.t),
      lr,
    ),
  );
};

/** Apply an averaged weight delta (pseudo-gradient = start - end) with the outer optimizer. */
export const applyOuter = (model: GPT, outer: NesterovSGD, delta: Float32Array) => {
  setGrads(model, delta);
  outer.step(model.trainable.map((p) => p.t));
};
