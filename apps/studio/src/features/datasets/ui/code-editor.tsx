import { useRef, useState, type CSSProperties } from "react";
import { highlight } from "sugar-high";
import { complete } from "@/features/datasets/helpers/complete";

const colors = {
  "--sh-keyword": "#ff7ab2",
  "--sh-string": "#8fe388",
  "--sh-class": "#e6b35a",
  "--sh-property": "#7cc7ff",
  "--sh-entity": "#4fd6c9",
  "--sh-jsxliterals": "#b39dff",
  "--sh-identifier": "var(--foreground)",
  "--sh-sign": "var(--muted-foreground)",
  "--sh-comment": "#6b8299",
} as CSSProperties;

/** A textarea with its text coloured: the colours are drawn under a see-through textarea. Both share one grid cell, font and wrapping, so the box grows with the code and nothing has to scroll in step.
 *  Names that finish what is being typed show under the code: Tab takes the first, Esc hides them. */
export function CodeEditor({ value, onChange, label }: { value: string; onChange: (v: string) => void; label: string }) {
  const layer = "col-start-1 row-start-1 min-w-0 px-3 py-2 font-mono text-sm break-words whitespace-pre-wrap [tab-size:2]";
  const area = useRef<HTMLTextAreaElement>(null),
    // null: nothing to suggest (not typing, or dismissed)
    [caret, setCaret] = useState<number | null>(null),
    { part, options } = caret === null ? { part: "", options: [] } : complete(value, caret);
  const take = (name: string) => {
    area.current!.setSelectionRange(caret! - part.length, caret!);
    document.execCommand("insertText", false, name); // keeps the browser's undo
  };
  return (
    <div className="rounded-md border border-input shadow-xs focus-within:border-ring focus-within:ring-[3px] focus-within:ring-ring/50" style={colors}>
      <div className="grid min-h-52">
        {/* highlight() escapes the code; the space keeps a last empty line as tall as in the textarea */}
        <div aria-hidden translate="no" className={layer} dangerouslySetInnerHTML={{ __html: `${highlight(value)} ` }} />
        <textarea
          ref={area}
          aria-label={label}
          spellCheck={false}
          className={`${layer} resize-none overflow-hidden bg-transparent text-transparent caret-foreground outline-none`}
          value={value}
          onChange={(e) => {
            onChange(e.target.value);
            setCaret(e.target.selectionStart);
          }}
          onClick={() => setCaret(null)}
          onBlur={() => setCaret(null)}
          onKeyDown={(e) => {
            if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End" || e.key === "Escape") setCaret(null);
            else if (e.key === "Tab" && !e.shiftKey && options.length) {
              e.preventDefault();
              take(options[0]!);
            }
          }}
        />
      </div>
      {options.length > 0 && (
        <div translate="no" className="flex flex-wrap items-center gap-1 border-t px-2 py-1 font-mono text-xs">
          {options.map((name, i) => (
            // mousedown is stopped so the textarea keeps the focus and the selection
            <button key={name} type="button" className={`rounded px-1.5 py-0.5 hover:bg-accent ${i === 0 ? "bg-accent" : ""}`} onMouseDown={(e) => e.preventDefault()} onClick={() => take(name)}>
              {name}
            </button>
          ))}
          <kbd className="ml-auto text-muted-foreground">Tab</kbd>
        </div>
      )}
    </div>
  );
}
