import type { ChatMessage } from "@/lib/client/types";

/** The visible text of any message, including one still streaming. */
export const messageText = (m: ChatMessage): string =>
  m.role === "user" ? m.text : (m.streaming ? m.streamText : m.text) || "";

export type ChatTurn = { role: "user" | "assistant"; text: string };

/** The last few turns, within the API's limits. The prompt itself is written by the server. */
export const recentTurns = (messages: ChatMessage[]): ChatTurn[] =>
  messages
    .slice(-6)
    .map((m) => ({ role: m.role, text: messageText(m).slice(0, 4000) }))
    .filter((m) => m.text);
