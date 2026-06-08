'use client';

import { useEffect, useState } from 'react';

interface Props {
  retrievalMs?: number;
  rankingMs?: number;
  corpusSize: number;
  retrievedCount: number;
  displayCount: number;
}

interface StageProps {
  label: string;
  sublabel: string;
  badge?: string;
  active?: boolean;
  timing?: number;
}

function Stage({ label, sublabel, badge, active, timing }: StageProps) {
  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: 4,
        minWidth: 110,
      }}
    >
      <div
        style={{
          border: `1px solid ${active ? '#f97316' : '#2a2a2a'}`,
          background: active ? '#0d0500' : '#080808',
          padding: '10px 14px',
          width: '100%',
          boxSizing: 'border-box',
          textAlign: 'center',
          position: 'relative',
          transition: 'border-color 0.2s, background 0.2s',
        }}
      >
        <div
          style={{
            fontSize: 11,
            color: active ? '#f97316' : '#888',
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
            fontFamily: 'system-ui, sans-serif',
            fontWeight: 300,
            marginBottom: 3,
          }}
        >
          {label}
        </div>
        {badge && (
          <div
            style={{
              fontSize: 9,
              color: '#555',
              fontFamily: 'system-ui, sans-serif',
              letterSpacing: '0.04em',
            }}
          >
            {badge}
          </div>
        )}
      </div>
      {timing !== undefined && (
        <div
          style={{
            fontSize: 9,
            color: '#f97316',
            fontFamily: 'system-ui, sans-serif',
            letterSpacing: '0.06em',
            background: '#0d0500',
            border: '1px solid #f9731640',
            padding: '2px 7px',
          }}
        >
          {timing}ms
        </div>
      )}
      {!timing && (
        <div style={{ height: 22 }} />
      )}
      <div
        style={{
          fontSize: 10,
          color: '#333',
          fontFamily: 'system-ui, sans-serif',
          letterSpacing: '0.04em',
        }}
      >
        {sublabel}
      </div>
    </div>
  );
}

function Arrow({ active, animOffset }: { active?: boolean; animOffset: number }) {
  const color = active ? '#f97316' : '#222';
  const headLen = 7;

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        paddingBottom: 30,
        width: 48,
        flexShrink: 0,
        position: 'relative',
      }}
    >
      <svg width={48} height={16} style={{ overflow: 'visible' }}>
        {/* Dashed line */}
        <line x1={0} y1={8} x2={48 - headLen} y2={8} stroke={color} strokeWidth={1} strokeDasharray="4 3" strokeDashoffset={-animOffset} />
        {/* Arrowhead */}
        <polygon points={`${48},8 ${48 - headLen},4 ${48 - headLen},12`} fill={color} />
      </svg>
    </div>
  );
}

export default function PipelineStages({
  retrievalMs,
  rankingMs,
  corpusSize,
  retrievedCount,
  displayCount,
}: Props) {
  const [animOffset, setAnimOffset] = useState(0);
  const isActive = retrievalMs !== undefined && rankingMs !== undefined;

  useEffect(() => {
    if (!isActive) return;
    let frame: number;
    const tick = () => {
      setAnimOffset((prev) => (prev + 0.4) % 14);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [isActive]);

  const stages: StageProps[] = [
    {
      label: 'Corpus',
      sublabel: 'source',
      badge: `${corpusSize} posts`,
      active: isActive,
    },
    {
      label: 'ANN Search',
      sublabel: 'retrieval',
      badge: 'two-tower similarity',
      active: isActive,
      timing: retrievalMs,
    },
    {
      label: `Top-${retrievedCount}`,
      sublabel: 'candidates',
      badge: `${retrievedCount} retrieved`,
      active: isActive,
    },
    {
      label: 'Ranker',
      sublabel: 'ranking',
      badge: 'transformer model',
      active: isActive,
      timing: rankingMs,
    },
    {
      label: `Feed`,
      sublabel: 'output',
      badge: `top ${displayCount} shown`,
      active: isActive,
    },
  ];

  const totalMs = (retrievalMs ?? 0) + (rankingMs ?? 0);

  return (
    <div
      style={{
        background: '#000',
        border: '1px solid #1a1a1a',
        padding: '16px',
        fontFamily: 'system-ui, sans-serif',
      }}
    >
      {/* Title row */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: 16,
        }}
      >
        <span
          style={{
            fontSize: 10,
            letterSpacing: '0.12em',
            color: '#555',
            textTransform: 'uppercase',
            fontWeight: 300,
          }}
        >
          Pipeline Stages
        </span>
        {isActive && (
          <span
            style={{
              fontSize: 10,
              color: '#f97316',
              letterSpacing: '0.06em',
              border: '1px solid #f9731640',
              padding: '2px 10px',
              background: '#0d0500',
            }}
          >
            {totalMs}ms total
          </span>
        )}
        {!isActive && (
          <span style={{ fontSize: 10, color: '#333', letterSpacing: '0.06em' }}>
            awaiting run
          </span>
        )}
      </div>

      {/* Stage flow */}
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 0 }}>
        {stages.map((stage, i) => (
          <div key={stage.label} style={{ display: 'flex', alignItems: 'center', flex: i === stages.length - 1 ? '0 0 auto' : 1 }}>
            <Stage {...stage} />
            {i < stages.length - 1 && (
              <Arrow active={isActive} animOffset={animOffset} />
            )}
          </div>
        ))}
      </div>

      {/* Status bar */}
      {isActive && (
        <div
          style={{
            marginTop: 14,
            paddingTop: 10,
            borderTop: '1px solid #111',
            display: 'flex',
            gap: 20,
            fontSize: 10,
            color: '#555',
            letterSpacing: '0.06em',
          }}
        >
          <span>
            <span style={{ color: '#f97316' }}>retrieval</span> {retrievalMs}ms
          </span>
          <span>
            <span style={{ color: '#f97316' }}>ranking</span> {rankingMs}ms
          </span>
          <span>
            <span style={{ color: '#f97316' }}>precision@{displayCount}</span>{' '}
            {((displayCount / retrievedCount) * 100).toFixed(0)}%
          </span>
        </div>
      )}
    </div>
  );
}
