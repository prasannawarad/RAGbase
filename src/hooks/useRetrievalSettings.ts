import { useState } from "react";

/** Chunking + retrieval knobs shared by the sidebar, chat, chunk inspector and pipeline views. */
export function useRetrievalSettings() {
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(100);
  const [topK, setTopK] = useState(5);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.3);
  const [useHybridSearch, setUseHybridSearch] = useState(true);
  const [useRerank, setUseRerank] = useState(false); // LLM listwise rerank (2nd stage)
  const [useRewrite, setUseRewrite] = useState(false); // LLM query rewrite before retrieval
  const [useAgent, setUseAgent] = useState(false); // corrective-RAG agent (/api/agent)

  return {
    chunkSize, setChunkSize,
    chunkOverlap, setChunkOverlap,
    topK, setTopK,
    similarityThreshold, setSimilarityThreshold,
    useHybridSearch, setUseHybridSearch,
    useRerank, setUseRerank,
    useRewrite, setUseRewrite,
    useAgent, setUseAgent,
  };
}

export type RetrievalSettings = ReturnType<typeof useRetrievalSettings>;
