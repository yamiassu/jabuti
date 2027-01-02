import { expect, test } from "bun:test";
import { GPT } from "../model/index.ts";
import { add, cpu, matmul, matmulSum, randn, rng, setBackend, sum, Tensor, transpose, useBackend } from "../tensor/index.ts";
import { cudaAvailable } from "../tensor/app/cuda.ts";
import { nativeAvailable } from "../tensor/app/native.ts";
import { lossRows } from "./app/step.ts";

const random = (shape: number[], seed: number) => {
  const r = rng(seed);
  return new Tensor(
    Float32Array.from({ length: shape.reduce((a, b) => a * b, 1) }, () => randn(r)),
    shape,
    true,
  );
};
const close = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number) => {
  expect(b.length).toBe(a.length);
  for (let i = 0; i < a.length; i++) expect(Math.abs(a[i]! - b[i]!)).toBeLessThan(tol);
};

/** Output and grads of `matmulSum` + tied matmul, against the same thing spelled with `matmul`, `add` and `transpose`. */
const check = (tol: number) => {
  const run = (fused: boolean) => {
    // wide enough for the big device kernel, and not a multiple of its tile
    const as = [random([70, 66], 1), random([70, 66], 2), random([70, 66], 3)],
      ws = [random([66, 72], 4), random([66, 72], 5), random([66, 72], 6)],
      table = random([81, 72], 7);
    const h = fused ? matmulSum(as, ws) : as.map((a, i) => matmul(a, ws[i]!)).reduce(add);
    const out = fused ? matmul(h, table, true) : matmul(h, transpose(table));
    return { out, params: [...as, ...ws, table] };
  };
  const results = [false, true].map((fused) => {
    const { out, params } = run(fused);
    sum(out).backward();
    return [out.data, ...params.map((p) => p.grad!)];
  });
  results[0]!.forEach((x, i) => close(x, results[1]![i]!, tol));
};

test("summed and tied matmuls give the output and grads of the spelled-out ones", () => {
  setBackend(cpu);
  check(1e-3);
});

test.skipIf(!nativeAvailable())("summed and tied matmuls on the native kernels", () => {
  useBackend("native");
  check(1e-3);
  setBackend(cpu);
});

test.skipIf(!cudaAvailable())("a model step with several heads and LoRA on the output projection matches the cpu", async () => {
  const { computeGrads } = await import("./app/step.ts");
  const lora = { rank: 4, alpha: 8, targets: ["o", "q"] as ("o" | "q")[] };
  for (const extra of [{}, { lora }, { lora, headCheckpoint: true }, { lora, headCheckpoint: true, checkpoint: true, lossChunk: 7 }]) {
    const m = new GPT({ vocab: 97, ctx: 40, dim: 72, heads: 4, layers: 2, ...extra }, 3);
    m.trainable.forEach(({ t }) => t.data.forEach((_, i) => i % 3 === 0 && (t.data[i]! += 0.05)));
    const x = Int32Array.from({ length: 74 }, (_, i) => (i * 7) % 97),
      y = Int32Array.from({ length: 74 }, (_, i) => (i * 5 + 1) % 97);
    setBackend(cpu);
    const want = computeGrads(m, { x, y, B: 2, T: 37 });
    useBackend("cuda");
    const got = computeGrads(m, { x, y, B: 2, T: 37 });
    setBackend(cpu);
    expect(Math.abs(got.loss - want.loss)).toBeLessThan(1e-4);
    close(want.grads, got.grads, 2e-4);
  }
});

test("large outputs are sliced without being asked, small ones are not", () => {
  const cfg = { vocab: 32_000, ctx: 8, dim: 16, heads: 2, layers: 1 };
  expect(lossRows(cfg)).toBe(1048); // 2^25 floats / vocab
  expect(lossRows({ ...cfg, vocab: 2_000_000 })).toBe(64);
  expect(lossRows({ ...cfg, vocab: 256 })).toBeGreaterThan(100_000);
  expect(lossRows({ ...cfg, lossChunk: 5 })).toBe(5);
});

test.skipIf(!cudaAvailable())("distillation and MoE steps on the device match the cpu", async () => {
  const { computeGrads } = await import("./app/step.ts");
  const cfg = { vocab: 97, ctx: 40, dim: 72, heads: 4, layers: 2 },
    moe = { experts: 3, topk: 2 },
    teacher = new GPT({ ...cfg, dim: 96 }, 5),
    kd = { teacher, alpha: 0.4, temp: 2 };
  const x = Int32Array.from({ length: 74 }, (_, i) => (i * 7) % 97),
    y = Int32Array.from({ length: 74 }, (_, i) => (i * 5 + 1) % 97),
    batch = { x, y, B: 2, T: 37 };
  for (const [extra, teach] of [
    [{}, kd],
    [{ lossChunk: 7 }, kd],
    [{ moe }, undefined],
    [{ moe, lossChunk: 7, headCheckpoint: true }, undefined],
    [{ moe, microBatch: 1 }, kd],
  ] as const) {
    const m = new GPT({ ...cfg, ...extra }, 3);
    setBackend(cpu);
    const want = computeGrads(m, batch, teach);
    useBackend("cuda");
    const got = computeGrads(m, batch, teach);
    setBackend(cpu);
    expect(Math.abs(got.loss - want.loss)).toBeLessThan(1e-4);
    close(want.grads, got.grads, 2e-4);
  }
});
