import { useEffect, useRef, useState } from "react";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/shared/ui/dialog";
import { Input } from "@/shared/ui/input";
import { palette } from "@/shared/components/charts";
import { Field } from "@/shared/components/field";
import { attach, b64 } from "@/features/chat/helpers/media";
import { Previewed, Tok } from "@/features/tokenizers/domain/schemas";
import { useTokenizeFile } from "@/features/tokenizers/io/hooks";

const ACCEPT: Record<string, string> = { image: "image/*", audio: "audio/*", video: "video/*", "3d": ".glb" };

/** Tokenize a file and draw what the tokens decode back to. */
export function MediaDialog({ tok, onClose }: { tok: Tok; onClose: () => void }) {
  const run = useTokenizeFile();
  const [error, setError] = useState("");
  const pick = async (f?: File) => {
    if (!f) return;
    setError("");
    run.reset();
    try {
      // images and sound are converted in the browser, so the server needs no ffmpeg for them
      const file = tok.modality === "image" || tok.modality === "audio" ? (await attach(f)).data : await b64(f);
      run.mutate({ tokenizer: tok.id, file });
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const d = run.data;
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle className="font-mono">{tok.id}</DialogTitle>
          <DialogDescription>Pick a file to see its tokens and what they decode back to.</DialogDescription>
        </DialogHeader>
        <Field label="File">
          <Input type="file" accept={ACCEPT[tok.modality]} onChange={(e) => pick(e.target.files?.[0])} />
        </Field>
        {(error || run.error) && <span className="text-sm text-destructive">{error || run.error?.message}</span>}
        {d && (
          <div className="grid min-w-0 gap-2">
            <span className="text-sm text-muted-foreground">{d.count.toLocaleString()} tokens</span>
            <span className="text-sm">What the model sees</span>
            {d.frames && (
              <div className="flex max-h-72 flex-wrap gap-1 overflow-auto">
                {d.frames.map((f, i) => (
                  <Frame key={i} frame={f} big={d.frames!.length === 1} />
                ))}
              </div>
            )}
            {d.pcm && <Wave pcm={d.pcm} />}
            {d.triangles && <Wireframe triangles={d.triangles} />}
            <div translate="no" className="max-h-24 overflow-auto rounded-md border bg-background/40 p-2 font-mono text-xs break-words">
              {d.ids.join(" ")}
              {d.count > d.ids.length && " …"}
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}

function Frame({ frame: { w, h, rgb }, big }: { frame: NonNullable<(typeof Previewed.infer)["frames"]>[number]; big: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const px = atob(rgb),
      img = new ImageData(w, h);
    for (let i = 0; i < w * h; i++) img.data.set([px.charCodeAt(i * 3), px.charCodeAt(i * 3 + 1), px.charCodeAt(i * 3 + 2), 255], i * 4);
    ref.current!.getContext("2d")!.putImageData(img, 0, 0);
  }, [w, h, rgb]);
  return <canvas ref={ref} width={w} height={h} className={`rounded-sm [image-rendering:pixelated] ${big ? "size-64" : "size-16"}`} />;
}

/** One vertical line per column, from the lowest to the highest sample in it. */
function Wave({ pcm }: { pcm: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!,
      g = c.getContext("2d")!,
      per = pcm.length / c.width;
    g.clearRect(0, 0, c.width, c.height);
    g.fillStyle = palette[0]!;
    for (let x = 0; x < c.width; x++) {
      let lo = 0,
        hi = 0;
      for (let i = Math.floor(x * per); i < Math.min(pcm.length, Math.ceil((x + 1) * per)); i++) {
        lo = Math.min(lo, pcm[i]!);
        hi = Math.max(hi, pcm[i]!);
      }
      g.fillRect(x, ((1 - hi) * c.height) / 2, 1, Math.max(1, ((hi - lo) * c.height) / 2));
    }
  }, [pcm]);
  return <canvas ref={ref} width={600} height={120} className="w-full rounded-md border" />;
}

/** The mesh's edges, turned around its vertical axis by the slider. No depth or shading: enough to recognise the shape. */
function Wireframe({ triangles }: { triangles: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [angle, setAngle] = useState(30);
  useEffect(() => {
    const c = ref.current!,
      g = c.getContext("2d")!,
      cos = Math.cos((angle * Math.PI) / 180),
      sin = Math.sin((angle * Math.PI) / 180),
      scale = c.width * 0.55;
    g.clearRect(0, 0, c.width, c.height);
    g.strokeStyle = palette[0]!;
    g.lineWidth = 0.6;
    g.beginPath();
    for (let t = 0; t + 9 <= triangles.length; t += 9) {
      for (let k = 0; k < 3; k++) {
        const [x, y, z] = [triangles[t + k * 3]!, triangles[t + k * 3 + 1]!, triangles[t + k * 3 + 2]!],
          side = x * cos + z * sin,
          depth = z * cos - x * sin,
          px = c.width / 2 + side * scale,
          py = c.height / 2 - (y * 0.94 - depth * 0.34) * scale; // looking slightly from above
        k ? g.lineTo(px, py) : g.moveTo(px, py);
      }
      g.closePath();
    }
    g.stroke();
  }, [triangles, angle]);
  return (
    <div className="grid justify-items-center gap-1">
      <canvas ref={ref} width={360} height={360} className="max-w-full rounded-md border" />
      <input type="range" aria-label="Rotate" min={0} max={360} value={angle} onChange={(e) => setAngle(+e.target.value)} className="w-64" />
    </div>
  );
}
