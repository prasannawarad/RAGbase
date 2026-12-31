import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import MoreDocuments from "@/components/MoreDocuments";
import { S } from "@/components/styles";
import { ConfBadge, SearchModeBadge, ViewTitle } from "@/components/ui";
import type { DocumentsState } from "@/hooks/useDocuments";
import { plural } from "@/lib/client/plural";
import type { QueryLogEntry } from "@/lib/client/types";

const TICK = { fontSize: 11, fill: "var(--muted)" };
const TOOLTIP = { background: "var(--surface)", color: "var(--text-bright)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 11 };

function summarizeQueries(queryLog: QueryLogEntry[]) {
  if (!queryLog.length) return null;
  const count = (level: string) => queryLog.filter((q) => q.confidence === level).length;
  return {
    total: queryLog.length,
    avgScore: queryLog.reduce((s, q) => s + q.topScore, 0) / queryLog.length,
    confidence: [
      { name: "High", value: count("high"), fill: "var(--accent)" },
      { name: "Medium", value: count("medium"), fill: "var(--warn)" },
      { name: "Low", value: count("low"), fill: "var(--danger)" },
    ].filter((d) => d.value > 0),
  };
}

export default function AnalyticsView({ docs, queryLog }: { docs: DocumentsState; queryLog: QueryLogEntry[] }) {
  const chunkDistribution = useMemo(
    () =>
      docs.documents.map((d) => ({
        name: d.name.length > 15 ? d.name.substring(0, 15) + "…" : d.name,
        chunks: d.chunks,
      })),
    [docs.documents]
  );
  const queryStats = useMemo(() => summarizeQueries(queryLog), [queryLog]);

  return (
    <div style={{ animation: "fadeUp 0.4s ease" }}>
      <div style={S.viewHead}>
        <div>
          <ViewTitle>Analytics</ViewTitle>
          <p className="text-sm text-[var(--text)] md:text-base">{plural(queryLog.length, "query", "queries")} logged · {plural(docs.totalDocuments, "document")}</p>
        </div>
      </div>

      {/* KPI Row */}
      <div className="mb-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-2 lg:grid-cols-4">
        {[
          { label: "Documents", value: docs.totalDocuments, color: "var(--primary)" },
          { label: "Total Chunks", value: docs.totalChunks, color: "var(--accent)" },
          { label: "Queries", value: queryLog.length, color: "var(--accent2)" },
          {
            label: "Avg Top Score",
            value: queryStats ? (queryStats.avgScore * 100).toFixed(1) + "%" : "—",
            color: "var(--warn)",
          },
        ].map((kpi) => (
          <div key={kpi.label} style={{ ...S.card, textAlign: "center", marginBottom: 0 }}>
            <div style={{ fontSize: 22, fontWeight: 800, color: kpi.color, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{kpi.value}</div>
            <div style={{ fontSize: 12, color: "var(--text)", marginTop: 2, textTransform: "uppercase", letterSpacing: "0.05em" }}>{kpi.label}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        {/* Chunks per document */}
        <div style={S.card}>
          <h3 style={S.cardTitle}>Chunks per Document</h3>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={chunkDistribution}>
              <XAxis dataKey="name" tick={TICK} />
              <YAxis tick={TICK} />
              <Tooltip contentStyle={TOOLTIP} />
              <Bar dataKey="chunks" fill="var(--primary)" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <MoreDocuments docs={docs} auto />
        </div>

        {/* Confidence distribution */}
        <div style={S.card}>
          <h3 style={S.cardTitle}>Confidence Distribution</h3>
          {queryStats ? (
            <>
              <ResponsiveContainer width="100%" height={160}>
                <PieChart>
                  <Pie
                    data={queryStats.confidence}
                    cx="50%" cy="50%" outerRadius={62}
                    dataKey="value"
                    stroke={queryStats.confidence.length > 1 ? "var(--surface)" : "none"}
                  >
                    {queryStats.confidence.map((d) => (
                      <Cell key={d.name} fill={d.fill} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={TOOLTIP} />
                </PieChart>
              </ResponsiveContainer>
              <div className="mt-2 flex flex-wrap justify-center gap-2">
                {queryStats.confidence.map((d) => (
                  <span key={d.name} className="chip" style={{ background: `color-mix(in srgb, ${d.fill} 14%, transparent)`, color: d.fill }}>
                    {d.name} · {Math.round((d.value / queryStats.total) * 100)}%
                  </span>
                ))}
              </div>
            </>
          ) : (
            <div style={{ height: 160, display: "flex", alignItems: "center", justifyContent: "center" }}>
              <p style={{ fontSize: 12, color: "var(--text)" }}>No queries yet</p>
            </div>
          )}
        </div>

        {/* Retrieval scores over time */}
        {queryLog.length > 0 && (
          <div style={{ ...S.card, gridColumn: "1 / -1" }}>
            <h3 style={S.cardTitle}>Retrieval Score per Query</h3>
            <ResponsiveContainer width="100%" height={120}>
              <LineChart data={queryLog.map((q, i) => ({ idx: i + 1, score: parseFloat((q.topScore * 100).toFixed(1)) }))}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis dataKey="idx" tick={TICK} label={{ value: "Query #", position: "insideBottom", offset: -2, fontSize: 11, fill: "var(--muted)" }} />
                <YAxis tick={TICK} domain={[0, 100]} unit="%" />
                <Tooltip
                  contentStyle={TOOLTIP}
                  formatter={(v) => [v + "%", "Top Score"]}
                />
                <Line type="monotone" dataKey="score" stroke="var(--accent)" strokeWidth={2} dot={{ r: 3, fill: "var(--accent)" }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Query Log */}
      {queryLog.length > 0 && (
        <div style={{ ...S.card, marginTop: 12 }}>
          <h3 style={S.cardTitle}>Query Log</h3>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
              <thead>
                <tr>
                  {["#", "Question", "Mode", "Confidence", "Top Score", "Sources", "Time"].map((h) => (
                    <th key={h} style={{ padding: "6px 8px", textAlign: "left", color: "var(--text)", fontWeight: 700, fontSize: 12, textTransform: "uppercase", fontFamily: "var(--font-mono), ui-monospace, monospace", borderBottom: "1px solid var(--border)" }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {queryLog.map((q, i) => (
                  <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                    <td style={{ padding: "6px 8px", color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{i + 1}</td>
                    <td style={{ padding: "6px 8px", color: "var(--text-bright)", maxWidth: 240, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{q.question}</td>
                    <td style={{ padding: "6px 8px" }}><SearchModeBadge mode={q.searchMode} /></td>
                    <td style={{ padding: "6px 8px" }}><ConfBadge level={q.confidence} /></td>
                    <td style={{ padding: "6px 8px", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent)" }}>{(q.topScore * 100).toFixed(1)}%</td>
                    <td style={{ padding: "6px 8px", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--text)" }}>{q.sourcesUsed}</td>
                    <td style={{ padding: "6px 8px", color: "var(--text)", fontSize: 12 }}>{q.timestamp}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
