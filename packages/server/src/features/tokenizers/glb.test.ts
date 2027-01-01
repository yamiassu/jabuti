import { expect, test } from "bun:test";
import { decodeGlb, get, meshGlb, type Mesh } from "./index.ts";

/** A minimal .glb: one indexed triangle under a parent node that moves it. */
const glb = (node: object = {}, extra: object = {}) => {
  const bin = new Uint8Array(44),
    v = new DataView(bin.buffer);
  [0, 0, 0, 1, 0, 0, 0, 1, 0].forEach((x, i) => v.setFloat32(i * 4, x, true));
  [0, 1, 2].forEach((x, i) => v.setUint16(36 + i * 2, x, true));
  let json = JSON.stringify({
    asset: { version: "2.0" },
    scenes: [{ nodes: [0] }],
    nodes: [{ children: [1], ...node }, { mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
      { bufferView: 1, componentType: 5123, count: 3, type: "SCALAR" },
    ],
    bufferViews: [
      { buffer: 0, byteLength: 36 },
      { buffer: 0, byteOffset: 36, byteLength: 6 },
    ],
    buffers: [{ byteLength: 44 }],
    ...extra,
  });
  json += " ".repeat((4 - (json.length % 4)) % 4);
  const out = new Uint8Array(28 + json.length + bin.length),
    o = new DataView(out.buffer);
  [0x46546c67, 2, out.length, json.length, 0x4e4f534a].forEach((x, i) => o.setUint32(i * 4, x, true));
  out.set(new TextEncoder().encode(json), 20);
  o.setUint32(20 + json.length, bin.length, true);
  o.setUint32(24 + json.length, 0x004e4942, true);
  out.set(bin, 28 + json.length);
  return out;
};

test("mesh/glb: reads a .glb with node transforms, 9 tokens per triangle, round-trips", () => {
  expect([...decodeGlb(glb({ translation: [5, 0, 0], scale: [2, 2, 2] })).triangles]).toEqual([5, 0, 0, 7, 0, 0, 5, 2, 0]);
  const t = get("mesh/glb"),
    ids = t.encode(glb());
  expect(ids.length).toBe(9);
  expect(Math.max(...ids)).toBeLessThan(t.vocabSize);
  expect([...t.encode(glb({ translation: [5, 3, 1], scale: [2, 2, 2] }))]).toEqual([...ids]); // position and scale don't matter
  expect([...t.encode(t.decode(ids))]).toEqual([...ids]);
});

test("mesh/glb: triangle and corner order don't matter, winding does", () => {
  const t = meshGlb(),
    mesh = (...p: number[]): Mesh => ({ triangles: Float32Array.from(p) }),
    a = [0, 0, 0, 1, 0, 0, 0, 1, 0],
    b = [0, 0, 1, 1, 0, 1, 0, 1, 1];
  expect([...t.encode(mesh(...a, ...b))]).toEqual([...t.encode(mesh(...b, ...a.slice(3), ...a.slice(0, 3)))]);
  expect([...t.encode(mesh(...a))]).not.toEqual([...t.encode(mesh(...a.slice(0, 3), ...a.slice(6), ...a.slice(3, 6)))]);
});

test("mesh/glb: refuses what it cannot read", () => {
  expect(() => decodeGlb(new Uint8Array(30))).toThrow("not a glTF");
  expect(() => decodeGlb(glb({}, { extensionsRequired: ["KHR_draco_mesh_compression"] }))).toThrow("compressed");
});
