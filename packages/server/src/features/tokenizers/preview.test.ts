import { expect, test } from "bun:test";
import { routes } from "./api/routes.ts";

test("POST /api/tokenize with a file returns the ids and a drawable reconstruction", async () => {
  // 44-byte WAV header + 4 silent 16-bit samples at 8 kHz
  const wav = Buffer.alloc(52);
  wav.write("RIFF");
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(8000, 24);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(8, 40);
  const res = await routes({} as any)("POST /api/tokenize", new URLSearchParams(), { tokenizer: "audio/mulaw", file: wav.toString("base64") });
  const out = (await res!.json()) as { count: number; pcm: number[]; rate: number };
  expect(out.count).toBe(4);
  expect(out.pcm.length).toBe(4);
  expect(out.rate).toBe(8000);
});
