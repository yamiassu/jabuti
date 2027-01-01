import type { Tokenizer } from "../../domain/tokenizer.ts";

/** A triangle soup: 9 numbers (3 corners × xyz) per triangle. */
export interface Mesh {
  triangles: Float32Array;
}

const COMPONENT: Record<number, { size: number; get: (v: DataView, at: number) => number; max?: number }> = {
  5120: { size: 1, get: (v, o) => v.getInt8(o), max: 127 },
  5121: { size: 1, get: (v, o) => v.getUint8(o), max: 255 },
  5122: { size: 2, get: (v, o) => v.getInt16(o, true), max: 32767 },
  5123: { size: 2, get: (v, o) => v.getUint16(o, true), max: 65535 },
  5125: { size: 4, get: (v, o) => v.getUint32(o, true) },
  5126: { size: 4, get: (v, o) => v.getFloat32(o, true) },
};

/** Column-major 4×4, as glTF stores it. */
const mul = (a: number[], b: number[]) => Array.from({ length: 16 }, (_, i) => [0, 1, 2, 3].reduce((s, k) => s + a[k * 4 + (i % 4)]! * b[(i >> 2) * 4 + k]!, 0));

const local = ({ matrix, translation: [x, y, z] = [0, 0, 0], rotation: [a, b, c, d] = [0, 0, 0, 1], scale: [i, j, k] = [1, 1, 1] }: any): number[] =>
  matrix ?? [
    (1 - 2 * (b * b + c * c)) * i, 2 * (a * b + c * d) * i, 2 * (a * c - b * d) * i, 0,
    2 * (a * b - c * d) * j, (1 - 2 * (a * a + c * c)) * j, 2 * (b * c + a * d) * j, 0,
    2 * (a * c + b * d) * k, 2 * (b * c - a * d) * k, (1 - 2 * (a * a + b * b)) * k, 0,
    x, y, z, 1,
  ]; // prettier-ignore

/** The triangles of a .glb file's default scene, in world space. Geometry only: materials, textures, UVs, skins and animations are ignored. */
export const decodeGlb = (file: Uint8Array): Mesh => {
  const v = new DataView(file.buffer, file.byteOffset, file.byteLength);
  if (file.length < 20 || v.getUint32(0, true) !== 0x46546c67 || v.getUint32(4, true) !== 2) throw new Error("not a glTF 2.0 binary (.glb) file");
  let gltf: any,
    bin: DataView = new DataView(new ArrayBuffer(0));
  for (let o = 12; o + 8 <= file.length;) {
    const n = v.getUint32(o, true),
      kind = v.getUint32(o + 4, true);
    if (kind === 0x4e4f534a) gltf = JSON.parse(new TextDecoder().decode(file.subarray(o + 8, o + 8 + n)));
    else if (kind === 0x004e4942) bin = new DataView(file.buffer, file.byteOffset + o + 8, n);
    o += 8 + n;
  }
  if (!gltf) throw new Error("this .glb has no JSON chunk");
  const packed = (gltf.extensionsRequired ?? []).find((e: string) => /draco|meshopt/i.test(e));
  if (packed) throw new Error(`compressed .glb (${packed}) is not supported; export it without compression`);

  /** Reads an accessor as a flat list of numbers, `width` per element. */
  const read = (index: number, width: number): number[] => {
    const a = gltf.accessors[index],
      view = gltf.bufferViews[a.bufferView],
      type = COMPONENT[a.componentType];
    if (!view || a.sparse || view.buffer !== 0 || gltf.buffers[0].uri || !type) throw new Error("unsupported .glb accessor (sparse, or data outside the file)");
    const start = (view.byteOffset ?? 0) + (a.byteOffset ?? 0),
      stride = view.byteStride ?? width * type.size,
      out = new Array<number>(a.count * width);
    for (let i = 0; i < a.count; i++)
      for (let c = 0; c < width; c++) {
        const x = type.get(bin, start + i * stride + c * type.size);
        out[i * width + c] = a.normalized && type.max ? Math.max(-1, x / type.max) : x;
      }
    return out;
  };

  const out: number[] = [];
  const visit = (id: number, parent: number[]) => {
    const node = gltf.nodes[id],
      m = mul(parent, local(node)),
      // a mirroring transform turns faces inside out; swapping two corners turns them back
      mirrored = m[0]! * (m[5]! * m[10]! - m[6]! * m[9]!) - m[4]! * (m[1]! * m[10]! - m[2]! * m[9]!) + m[8]! * (m[1]! * m[6]! - m[2]! * m[5]!) < 0;
    for (const p of gltf.meshes?.[node.mesh]?.primitives ?? []) {
      const mode = p.mode ?? 4;
      if (mode < 4 || p.attributes.POSITION === undefined) continue; // points and lines
      const pos = read(p.attributes.POSITION, 3),
        idx = p.indices === undefined ? Array.from({ length: pos.length / 3 }, (_, i) => i) : read(p.indices, 1);
      const corner = (i: number) => {
        if (i * 3 >= pos.length) throw new Error("corrupt .glb: vertex index out of range");
        const [x, y, z] = [pos[i * 3]!, pos[i * 3 + 1]!, pos[i * 3 + 2]!];
        for (let r = 0; r < 3; r++) out.push(m[r]! * x + m[4 + r]! * y + m[8 + r]! * z + m[12 + r]!);
      };
      const count = mode === 4 ? Math.floor(idx.length / 3) : idx.length - 2;
      for (let t = 0; t < count; t++) {
        const [a, b, c] = mode === 4 ? [t * 3, t * 3 + 1, t * 3 + 2] : mode === 5 ? [t, t + 1 + (t % 2), t + 2 - (t % 2)] : [0, t + 1, t + 2];
        for (const i of mirrored ? [a, c!, b!] : [a, b!, c!]) corner(idx[i!]!);
      }
    }
    for (const child of node.children ?? []) visit(child, m);
  };
  // ponytail: skinned meshes get their node's transform instead of the bind pose; apply joints if rigged characters come out misplaced
  const identity = local({});
  for (const id of gltf.scenes?.[gltf.scene ?? 0]?.nodes ?? []) visit(id, identity);
  return { triangles: Float32Array.from(out) };
};

/**
 * 3D mesh → 9 tokens per triangle (3 corners × y, z, x), each coordinate snapped to `levels` steps of the model's bounding cube.
 * Corners and triangles are put in a fixed order (lowest first, winding kept), so the same shape always reads the same way.
 * Decoding gives the triangles back centred in a cube of side 1: position and scale are not kept.
 */
export const meshGlb = ({ id = "mesh/glb", levels = 128 } = {}): Tokenizer<Uint8Array | Mesh> => ({
  id,
  modality: "3d",
  vocabSize: levels,
  encode(raw) {
    const { triangles } = raw instanceof Uint8Array ? decodeGlb(raw) : raw,
      lo = [Infinity, Infinity, Infinity],
      hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < triangles.length; i++) {
      lo[i % 3] = Math.min(lo[i % 3]!, triangles[i]!);
      hi[i % 3] = Math.max(hi[i % 3]!, triangles[i]!);
    }
    const side = Math.max(...hi.map((h, c) => h - lo[c]!)) || 1,
      q = (x: number, c: number) => Math.max(0, Math.min(levels - 1, Math.round(((x - (lo[c]! + hi[c]!) / 2) / side + 0.5) * (levels - 1))));
    const order = (a: number[], b: number[]) => {
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i]! - b[i]!;
      return 0;
    };
    const faces: number[][] = [];
    for (let t = 0; t + 9 <= triangles.length; t += 9) {
      const p = [0, 3, 6].map((o) => [1, 2, 0].map((c) => q(triangles[t + o + c]!, c))); // y (up in glTF), z, x
      if (!order(p[0]!, p[1]!) || !order(p[1]!, p[2]!) || !order(p[0]!, p[2]!)) continue; // collapsed by the grid
      const first = p.indexOf([...p].sort(order)[0]!);
      faces.push([0, 1, 2].flatMap((k) => p[(first + k) % 3]!));
    }
    return Int32Array.from(faces.sort(order).flat());
  },
  decode(ids) {
    const triangles = new Float32Array(ids.length - (ids.length % 9));
    for (let i = 0; i < triangles.length; i += 3) {
      const [y, z, x] = [ids[i]!, ids[i + 1]!, ids[i + 2]!].map((t) => t / (levels - 1) - 0.5);
      triangles.set([x!, y!, z!], i);
    }
    return { triangles };
  },
});
