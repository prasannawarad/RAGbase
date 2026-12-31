import { Fragment, useMemo, type CSSProperties, type ReactNode } from "react";
import { CitedText } from "@/components/ui";
import { parseMarkdown, type Block, type Inline, type ListItem } from "@/lib/client/markdown";

/**
 * Answer text as React elements. Model output is untrusted: it only ever becomes text inside the fixed
 * elements below. Never add a link, an image, HTML, or an attribute taken from the text (ARCHITECTURE D8.4).
 */
export default function Markdown({
  text,
  streaming = false,
  onCitationClick,
  tail,
}: {
  text: string;
  /** The text is still growing. */
  streaming?: boolean;
  /** Without it, citations look the same but can't be pressed. */
  onCitationClick?: (sourceIndex: number) => void;
  /** Shown right after the last character (the streaming cursor). */
  tail?: ReactNode;
}) {
  const blocks = useMemo(() => parseMarkdown(text, streaming), [text, streaming]);
  const cite = (t: string) => <CitedText text={t} onCitationClick={onCitationClick} />;

  const inline = (nodes: Inline[]): ReactNode =>
    nodes.map((n, i) => {
      if (typeof n === "string") return <Fragment key={i}>{cite(n)}</Fragment>;
      if (n.type === "code") return <code key={i} style={CODE}>{cite(n.text)}</code>;
      const Tag = n.type;
      return <Tag key={i} style={n.type === "strong" ? { fontWeight: 700 } : undefined}>{inline(n.children)}</Tag>;
    });

  /** Items from `from` on that are at `level` or deeper, as nested lists. */
  const list = (items: ListItem[], from: number, level: number, end: ReactNode): { node: ReactNode; next: number } => {
    const rows: ReactNode[] = [];
    let i = from;
    while (i < items.length && items[i]!.level >= level) {
      const item = items[i]!;
      const at = i++;
      const nested = i < items.length && items[i]!.level > level ? list(items, i, level + 1, end) : null;
      if (nested) i = nested.next;
      rows.push(
        <li key={at} dir="auto" style={{ ...TEXT, paddingInlineStart: 22, marginTop: rows.length || level ? 4 : 0 }}>
          {/* Real text, so a copied answer keeps its numbers. */}
          <span style={{ display: "inline-block", minWidth: 22, marginInlineStart: -22, whiteSpace: "pre", color: "var(--text)" }}>
            {`${item.ordered ? item.marker : "•"} `}
          </span>
          {inline(item.children)}
          {at === items.length - 1 && end}
          {nested?.node}
        </li>
      );
    }
    const Tag = items[from]!.ordered ? "ol" : "ul";
    return { node: <Tag role="list" style={{ listStyle: "none", margin: 0, padding: 0 }}>{rows}</Tag>, next: i };
  };

  const render = (b: Block, end: ReactNode): ReactNode => {
    switch (b.type) {
      case "paragraph":
        return <p dir="auto" style={{ ...TEXT, margin: 0 }}>{inline(b.children)}{end}</p>;
      case "heading": {
        const Tag = b.level <= 2 ? "h3" : "h4";
        const fontSize = b.level === 1 ? 17 : b.level === 2 ? 15.5 : 14;
        return <Tag dir="auto" style={{ ...TEXT, margin: 0, fontSize, fontWeight: 700, lineHeight: 1.4 }}>{inline(b.children)}{end}</Tag>;
      }
      case "list":
        return list(b.items, 0, 0, end).node;
      case "code":
        return (
          <div style={BOX}>
            {b.info && <div className="mono" style={{ padding: "5px 12px", fontSize: 11, color: "var(--text)", borderBottom: "1px solid var(--border)", overflowWrap: "anywhere" }}>{cite(b.info)}</div>}
            <pre dir="ltr" tabIndex={0} role="group" aria-label="Code" className="mono" style={{ margin: 0, padding: "10px 12px", overflowX: "auto", fontSize: 12, lineHeight: 1.55 }}>
              {cite(b.text)}
              {end}
            </pre>
          </div>
        );
      case "table":
        return (
          <>
            <div tabIndex={0} role="group" aria-label="Table" style={{ ...BOX, overflowX: "auto" }}>
              {/* display and maxWidth undo the phone rule for tables in globals.css: here the box around it scrolls. */}
              <table style={{ display: "table", maxWidth: "none", width: "max-content", minWidth: "100%", borderCollapse: "collapse", fontSize: 12.5, lineHeight: 1.5 }}>
                <thead>
                  <tr>{b.head.map((c, i) => <th key={i} dir="auto" scope="col" style={{ ...CELL, fontWeight: 700, background: "var(--surface2)" }}>{inline(c)}</th>)}</tr>
                </thead>
                <tbody>
                  {b.rows.map((r, i) => (
                    <tr key={i}>{r.map((c, k) => <td key={k} dir="auto" style={{ ...CELL, borderTop: "1px solid var(--border)" }}>{inline(c)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
            {end}
          </>
        );
    }
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 10, fontSize: 13, color: "var(--text-bright)", lineHeight: 1.7 }}>
      {blocks.length ? blocks.map((b, i) => <div key={i}>{render(b, i === blocks.length - 1 ? tail : null)}</div>) : <div>{tail}</div>}
    </div>
  );
}

const TEXT: CSSProperties = { whiteSpace: "pre-wrap", overflowWrap: "anywhere", textAlign: "start" };
const CODE: CSSProperties = { fontFamily: "var(--font-mono), ui-monospace, monospace", fontSize: "0.92em", padding: "1px 5px", borderRadius: 4, background: "var(--surface3)" };
const BOX: CSSProperties = { border: "1px solid var(--border)", borderRadius: 8, background: "var(--surface2)", overflow: "hidden" };
/** A cell wraps at spaces, but not below a readable width: a wide table scrolls instead. */
const CELL: CSSProperties = { padding: "6px 10px", textAlign: "start", verticalAlign: "top", whiteSpace: "pre-wrap", minWidth: 70, maxWidth: 260, overflowWrap: "break-word" };
