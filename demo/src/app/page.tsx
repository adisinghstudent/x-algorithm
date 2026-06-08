"use client";

import { useState, useEffect, useCallback } from "react";
import HistoryEditor from "@/components/HistoryEditor";
import FeedResult from "@/components/FeedResult";
import TwoTowerViz from "@/components/TwoTowerViz";
import AttentionMaskViz from "@/components/AttentionMaskViz";
import PipelineStages from "@/components/PipelineStages";
import { SAMPLE_HISTORIES, UserAction, PipelineResult, MOCK_CORPUS } from "@/lib/algorithm";

type ActiveTab = "feed" | "architecture" | "attention";

export default function HomePage() {
  const [history, setHistory] = useState<UserAction[]>(SAMPLE_HISTORIES.tech);
  const [result, setResult] = useState<PipelineResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<ActiveTab>("feed");
  const [topKRetrieval, setTopKRetrieval] = useState(20);
  const [topKDisplay, setTopKDisplay] = useState(10);

  const runPipeline = useCallback(async (currentHistory: UserAction[]) => {
    setLoading(true);
    try {
      const response = await fetch("/api/pipeline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          history: currentHistory,
          topKRetrieval,
          topKDisplay,
          corpus: MOCK_CORPUS,
        }),
      });
      if (!response.ok) throw new Error("Pipeline request failed");
      const data: PipelineResult = await response.json();
      setResult(data);
    } catch (err) {
      console.error("Pipeline error:", err);
    } finally {
      setLoading(false);
    }
  }, [topKRetrieval, topKDisplay]);

  useEffect(() => {
    runPipeline(SAMPLE_HISTORIES.tech);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const tabs: { id: ActiveTab; label: string }[] = [
    { id: "feed", label: "FEED" },
    { id: "architecture", label: "ARCHITECTURE" },
    { id: "attention", label: "ATTENTION" },
  ];

  return (
    <div
      style={{
        minHeight: "100vh",
        background: "#000",
        color: "#fff",
        fontFamily: "system-ui, -apple-system, sans-serif",
      }}
    >
      {/* Header */}
      <header
        style={{
          borderBottom: "1px solid #1a1a1a",
          padding: "32px 40px 24px",
        }}
      >
        <h1
          style={{
            fontSize: "clamp(1.5rem, 4vw, 3rem)",
            fontWeight: 100,
            letterSpacing: "0.2em",
            textTransform: "uppercase",
            margin: 0,
            lineHeight: 1,
          }}
        >
          X For You Algorithm
        </h1>
        <p
          style={{
            marginTop: "8px",
            fontSize: "0.75rem",
            fontWeight: 300,
            letterSpacing: "0.1em",
            color: "#888",
            textTransform: "uppercase",
          }}
        >
          Phoenix Two-Tower Retrieval&nbsp;·&nbsp;Grok Transformer Ranking&nbsp;·&nbsp;Live Demo
        </p>
      </header>

      {/* Pipeline Stages Overview */}
      <div style={{ borderBottom: "1px solid #1a1a1a", padding: "16px 40px" }}>
        <PipelineStages
          retrievalMs={result?.retrievalMs}
          rankingMs={result?.rankingMs}
          corpusSize={MOCK_CORPUS.length}
          retrievedCount={result?.retrievedPosts.length ?? topKRetrieval}
          displayCount={result?.rankedPosts.length ?? topKDisplay}
        />
      </div>

      {/* Main two-column layout */}
      <div
        style={{
          display: "flex",
          gap: 0,
          alignItems: "flex-start",
          minHeight: "calc(100vh - 200px)",
        }}
      >
        {/* Left column — 35% */}
        <div
          style={{
            width: "35%",
            borderRight: "1px solid #1a1a1a",
            padding: "32px 40px",
            position: "sticky",
            top: 0,
            maxHeight: "calc(100vh - 200px)",
            overflowY: "auto",
          }}
        >
          {/* History Editor */}
          <section style={{ marginBottom: "32px" }}>
            <h2
              style={{
                fontSize: "0.65rem",
                fontWeight: 400,
                letterSpacing: "0.2em",
                textTransform: "uppercase",
                color: "#f97316",
                marginBottom: "16px",
                margin: "0 0 16px 0",
              }}
            >
              User History
            </h2>
            <HistoryEditor
              history={history}
              onChange={setHistory}
              sampleHistories={SAMPLE_HISTORIES}
            />
          </section>

          {/* Controls */}
          <section>
            <h2
              style={{
                fontSize: "0.65rem",
                fontWeight: 400,
                letterSpacing: "0.2em",
                textTransform: "uppercase",
                color: "#f97316",
                margin: "0 0 20px 0",
              }}
            >
              Parameters
            </h2>

            {/* topKRetrieval slider */}
            <div style={{ marginBottom: "20px" }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginBottom: "8px",
                }}
              >
                <label
                  style={{
                    fontSize: "0.7rem",
                    letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    color: "#aaa",
                    fontWeight: 300,
                  }}
                >
                  Retrieval Top-K
                </label>
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 400,
                    color: "#fff",
                    background: "#111",
                    padding: "2px 8px",
                    border: "1px solid #333",
                  }}
                >
                  {topKRetrieval}
                </span>
              </div>
              <input
                type="range"
                min={5}
                max={50}
                step={5}
                value={topKRetrieval}
                onChange={(e) => setTopKRetrieval(Number(e.target.value))}
                style={{
                  width: "100%",
                  accentColor: "#f97316",
                  cursor: "pointer",
                  background: "transparent",
                }}
              />
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.6rem",
                  color: "#555",
                  marginTop: "4px",
                }}
              >
                <span>5</span>
                <span>50</span>
              </div>
            </div>

            {/* topKDisplay slider */}
            <div style={{ marginBottom: "28px" }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginBottom: "8px",
                }}
              >
                <label
                  style={{
                    fontSize: "0.7rem",
                    letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    color: "#aaa",
                    fontWeight: 300,
                  }}
                >
                  Display Top-K
                </label>
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 400,
                    color: "#fff",
                    background: "#111",
                    padding: "2px 8px",
                    border: "1px solid #333",
                  }}
                >
                  {topKDisplay}
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={20}
                step={1}
                value={topKDisplay}
                onChange={(e) => setTopKDisplay(Number(e.target.value))}
                style={{
                  width: "100%",
                  accentColor: "#f97316",
                  cursor: "pointer",
                  background: "transparent",
                }}
              />
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.6rem",
                  color: "#555",
                  marginTop: "4px",
                }}
              >
                <span>1</span>
                <span>20</span>
              </div>
            </div>

            {/* Run Pipeline button */}
            <button
              onClick={() => runPipeline(history)}
              disabled={loading}
              style={{
                width: "100%",
                padding: "14px 0",
                background: loading ? "#fff" : "#000",
                color: loading ? "#000" : "#f97316",
                border: "1px solid #f97316",
                fontSize: "0.75rem",
                fontWeight: 500,
                letterSpacing: "0.25em",
                textTransform: "uppercase",
                cursor: loading ? "not-allowed" : "pointer",
                transition: "background 0.15s, color 0.15s",
                fontFamily: "system-ui, -apple-system, sans-serif",
              }}
            >
              {loading ? "RUNNING..." : "RUN PIPELINE"}
            </button>
          </section>
        </div>

        {/* Right column — 65% */}
        <div style={{ width: "65%", padding: "32px 40px" }}>
          {/* Tab navigation */}
          <div
            style={{
              display: "flex",
              borderBottom: "1px solid #1a1a1a",
              marginBottom: "28px",
              gap: 0,
            }}
          >
            {tabs.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                style={{
                  padding: "10px 24px",
                  background: "transparent",
                  border: "none",
                  borderBottom: activeTab === tab.id ? "2px solid #f97316" : "2px solid transparent",
                  color: activeTab === tab.id ? "#f97316" : "#555",
                  fontSize: "0.65rem",
                  fontWeight: 400,
                  letterSpacing: "0.2em",
                  textTransform: "uppercase",
                  cursor: "pointer",
                  transition: "color 0.15s, border-color 0.15s",
                  marginBottom: "-1px",
                  fontFamily: "system-ui, -apple-system, sans-serif",
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Tab content */}
          {activeTab === "feed" && (
            <div>
              {!result ? (
                <div
                  style={{
                    padding: "80px 0",
                    textAlign: "center",
                    color: "#333",
                    fontSize: "0.8rem",
                    letterSpacing: "0.1em",
                    textTransform: "uppercase",
                    fontWeight: 300,
                  }}
                >
                  Run the pipeline to see your personalized feed
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "40px" }}>
                  {/* Retrieved section */}
                  <section>
                    <h3
                      style={{
                        fontSize: "0.65rem",
                        fontWeight: 400,
                        letterSpacing: "0.2em",
                        textTransform: "uppercase",
                        color: "#888",
                        margin: "0 0 16px 0",
                      }}
                    >
                      Retrieved
                      <span
                        style={{
                          marginLeft: "8px",
                          fontSize: "0.6rem",
                          color: "#f97316",
                          background: "#1a0a00",
                          border: "1px solid #f97316",
                          padding: "1px 6px",
                        }}
                      >
                        {result.retrievedPosts.length}
                      </span>
                    </h3>
                    <FeedResult posts={result.retrievedPosts} stage="retrieved" />
                  </section>

                  {/* Ranked section */}
                  <section>
                    <h3
                      style={{
                        fontSize: "0.65rem",
                        fontWeight: 400,
                        letterSpacing: "0.2em",
                        textTransform: "uppercase",
                        color: "#888",
                        margin: "0 0 16px 0",
                      }}
                    >
                      Ranked
                      <span
                        style={{
                          marginLeft: "8px",
                          fontSize: "0.6rem",
                          color: "#f97316",
                          background: "#1a0a00",
                          border: "1px solid #f97316",
                          padding: "1px 6px",
                        }}
                      >
                        {result.rankedPosts.length}
                      </span>
                    </h3>
                    <FeedResult posts={result.rankedPosts} stage="ranked" />
                  </section>
                </div>
              )}
            </div>
          )}

          {activeTab === "architecture" && (
            <div>
              <TwoTowerViz
                userEmbedding={result?.userEmbedding ?? []}
                highlightedScore={result?.rankedPosts[0]?.userTowerScore}
              />
            </div>
          )}

          {activeTab === "attention" && (
            <div>
              <AttentionMaskViz
                seqLen={20}
                candidateStartOffset={history.length > 0 ? Math.min(history.length + 4, 16) : 12}
                title="Recsys Attention Mask"
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
