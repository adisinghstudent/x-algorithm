'use client';

import { useEffect, useRef, useState } from 'react';

interface Props {
  userEmbedding: number[];
  highlightedScore?: number;
}

const TOWER_BOX_W = 160;
const TOWER_BOX_H = 36;
const TOWER_GAP = 12;
const TOWER_X_LEFT = 20;
const TOWER_X_RIGHT = 480;
const TOWER_Y_START = 60;

const USER_TOWER_STEPS = [
  'User ID',
  'History Posts',
  'Transformer Encoder',
  'L2-Norm',
  'User Vector [D]',
];

const CANDIDATE_TOWER_STEPS = [
  'Post Embeddings',
  'Author Embeddings',
  'MLP Projection',
  'L2-Norm',
  'Candidate Vector [D]',
];

const MIDDLE_STEPS = ['Dot Product', 'ANN Search', 'Top-K Retrieved'];

function TowerBox({
  x,
  y,
  label,
  isLast,
  highlight,
}: {
  x: number;
  y: number;
  label: string;
  isLast?: boolean;
  highlight?: boolean;
}) {
  return (
    <g>
      <rect
        x={x}
        y={y}
        width={TOWER_BOX_W}
        height={TOWER_BOX_H}
        rx={0}
        fill={highlight ? '#f97316' : '#111'}
        stroke={highlight ? '#f97316' : '#333'}
        strokeWidth={1}
      />
      <text
        x={x + TOWER_BOX_W / 2}
        y={y + TOWER_BOX_H / 2}
        textAnchor="middle"
        dominantBaseline="middle"
        fill={highlight ? '#000' : '#fff'}
        fontSize={11}
        fontFamily="system-ui, sans-serif"
        fontWeight={isLast ? 400 : 300}
        letterSpacing="0.04em"
      >
        {label}
      </text>
      {!isLast && (
        <line
          x1={x + TOWER_BOX_W / 2}
          y1={y + TOWER_BOX_H}
          x2={x + TOWER_BOX_W / 2}
          y2={y + TOWER_BOX_H + TOWER_GAP}
          stroke="#444"
          strokeWidth={1}
        />
      )}
    </g>
  );
}

function MiniEmbeddingBar({ values }: { values: number[] }) {
  const max = Math.max(...values, 0.001);
  return (
    <div style={{ display: 'flex', gap: 2, alignItems: 'flex-end', height: 24 }}>
      {values.map((v, i) => (
        <div
          key={i}
          style={{
            width: 8,
            height: Math.max(3, (v / max) * 22),
            background: '#f97316',
            opacity: 0.7 + (v / max) * 0.3,
          }}
        />
      ))}
    </div>
  );
}

export default function TwoTowerViz({ userEmbedding, highlightedScore }: Props) {
  const [pulse, setPulse] = useState(0);
  const animRef = useRef<number>(null);
  const startRef = useRef<number>(0);

  useEffect(() => {
    if (highlightedScore === undefined) return;
    startRef.current = performance.now();
    const animate = (now: number) => {
      const t = ((now - startRef.current) / 1200) % 1;
      setPulse(t);
      animRef.current = requestAnimationFrame(animate);
    };
    animRef.current = requestAnimationFrame(animate);
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, [highlightedScore]);

  const totalTowerH = USER_TOWER_STEPS.length * (TOWER_BOX_H + TOWER_GAP) - TOWER_GAP;
  const middleX = TOWER_X_LEFT + TOWER_BOX_W + 30;
  const middleW = TOWER_X_RIGHT - TOWER_X_LEFT - TOWER_BOX_W - 60;
  const middleBoxW = 120;
  const middleBoxH = 32;
  const middleXCenter = middleX + middleW / 2;
  const middleYStart = TOWER_Y_START + totalTowerH / 2 - ((MIDDLE_STEPS.length * (middleBoxH + 10)) / 2);

  const svgW = TOWER_X_RIGHT + TOWER_BOX_W + 20;
  const svgH = TOWER_Y_START + totalTowerH + 80;

  // Pulse dot position along the connecting line
  const lineY1 = TOWER_Y_START + totalTowerH / 2;
  const lineX1 = TOWER_X_LEFT + TOWER_BOX_W;
  const lineX2 = TOWER_X_RIGHT;
  const pulseDotX = lineX1 + pulse * (middleXCenter - lineX1 - middleBoxW / 2);
  const pulseDotX2 = middleXCenter + middleBoxW / 2 + pulse * (lineX2 - (middleXCenter + middleBoxW / 2));

  return (
    <div style={{ background: '#000', fontFamily: 'system-ui, sans-serif' }}>
      {/* Tower labels */}
      <div style={{ display: 'flex', justifyContent: 'space-between', padding: '0 20px', paddingTop: 12 }}>
        <div style={{ width: TOWER_BOX_W, textAlign: 'center', color: '#f97316', fontSize: 11, letterSpacing: '0.1em', textTransform: 'uppercase', fontWeight: 300 }}>
          User Tower
        </div>
        <div style={{ color: '#555', fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.08em', alignSelf: 'center' }}>
          Retrieval Engine
        </div>
        <div style={{ width: TOWER_BOX_W, textAlign: 'center', color: '#f97316', fontSize: 11, letterSpacing: '0.1em', textTransform: 'uppercase', fontWeight: 300 }}>
          Candidate Tower
        </div>
      </div>

      <svg width={svgW} height={svgH} style={{ display: 'block' }}>
        {/* User tower boxes */}
        {USER_TOWER_STEPS.map((step, i) => (
          <TowerBox
            key={`u-${i}`}
            x={TOWER_X_LEFT}
            y={TOWER_Y_START + i * (TOWER_BOX_H + TOWER_GAP)}
            label={step}
            isLast={i === USER_TOWER_STEPS.length - 1}
            highlight={i === USER_TOWER_STEPS.length - 1}
          />
        ))}

        {/* Candidate tower boxes */}
        {CANDIDATE_TOWER_STEPS.map((step, i) => (
          <TowerBox
            key={`c-${i}`}
            x={TOWER_X_RIGHT}
            y={TOWER_Y_START + i * (TOWER_BOX_H + TOWER_GAP)}
            label={step}
            isLast={i === CANDIDATE_TOWER_STEPS.length - 1}
            highlight={i === CANDIDATE_TOWER_STEPS.length - 1}
          />
        ))}

        {/* Connecting lines: user tower → middle */}
        <line
          x1={lineX1}
          y1={lineY1}
          x2={middleXCenter - middleBoxW / 2}
          y2={lineY1}
          stroke="#333"
          strokeWidth={1}
          strokeDasharray="4 3"
        />
        {/* Connecting lines: middle → candidate tower */}
        <line
          x1={middleXCenter + middleBoxW / 2}
          y1={lineY1}
          x2={lineX2}
          y2={lineY1}
          stroke="#333"
          strokeWidth={1}
          strokeDasharray="4 3"
        />

        {/* Pulse dot */}
        {highlightedScore !== undefined && (
          <>
            <circle cx={pulseDotX} cy={lineY1} r={4} fill="#f97316" opacity={0.9} />
            <circle cx={pulseDotX2} cy={lineY1} r={4} fill="#f97316" opacity={0.9} />
          </>
        )}

        {/* Middle column */}
        {MIDDLE_STEPS.map((step, i) => {
          const boxY = middleYStart + i * (middleBoxH + 10);
          const isLast = i === MIDDLE_STEPS.length - 1;
          return (
            <g key={`m-${i}`}>
              <rect
                x={middleXCenter - middleBoxW / 2}
                y={boxY}
                width={middleBoxW}
                height={middleBoxH}
                fill={isLast ? '#1a0a00' : '#0a0a0a'}
                stroke={isLast ? '#f97316' : '#444'}
                strokeWidth={1}
              />
              <text
                x={middleXCenter}
                y={boxY + middleBoxH / 2}
                textAnchor="middle"
                dominantBaseline="middle"
                fill={isLast ? '#f97316' : '#ccc'}
                fontSize={10}
                fontFamily="system-ui, sans-serif"
                fontWeight={300}
                letterSpacing="0.04em"
              >
                {step}
              </text>
              {!isLast && (
                <line
                  x1={middleXCenter}
                  y1={boxY + middleBoxH}
                  x2={middleXCenter}
                  y2={boxY + middleBoxH + 10}
                  stroke="#444"
                  strokeWidth={1}
                />
              )}
            </g>
          );
        })}

        {/* Connector lines from towers to middle */}
        <line
          x1={TOWER_X_LEFT + TOWER_BOX_W / 2}
          y1={TOWER_Y_START + (USER_TOWER_STEPS.length - 1) * (TOWER_BOX_H + TOWER_GAP) + TOWER_BOX_H}
          x2={TOWER_X_LEFT + TOWER_BOX_W / 2}
          y2={lineY1}
          stroke="#f9731640"
          strokeWidth={1}
        />
        <line
          x1={TOWER_X_RIGHT + TOWER_BOX_W / 2}
          y1={TOWER_Y_START + (CANDIDATE_TOWER_STEPS.length - 1) * (TOWER_BOX_H + TOWER_GAP) + TOWER_BOX_H}
          x2={TOWER_X_RIGHT + TOWER_BOX_W / 2}
          y2={lineY1}
          stroke="#f9731640"
          strokeWidth={1}
        />

        {/* Score display */}
        {highlightedScore !== undefined && (
          <g>
            <text
              x={middleXCenter}
              y={middleYStart + MIDDLE_STEPS.length * (middleBoxH + 10) + 16}
              textAnchor="middle"
              fill="#888"
              fontSize={9}
              fontFamily="system-ui, sans-serif"
              letterSpacing="0.08em"
            >
              COSINE SIM
            </text>
            <text
              x={middleXCenter}
              y={middleYStart + MIDDLE_STEPS.length * (middleBoxH + 10) + 32}
              textAnchor="middle"
              fill="#f97316"
              fontSize={18}
              fontFamily="system-ui, sans-serif"
              fontWeight={200}
            >
              {highlightedScore.toFixed(3)}
            </text>
          </g>
        )}
      </svg>

      {/* User embedding visualization */}
      {userEmbedding.length > 0 && (
        <div style={{ padding: '8px 20px 16px', borderTop: '1px solid #111' }}>
          <div style={{ fontSize: 9, color: '#555', letterSpacing: '0.1em', textTransform: 'uppercase', marginBottom: 6 }}>
            User Embedding [8-dim]
          </div>
          <div style={{ display: 'flex', gap: 3, alignItems: 'flex-end' }}>
            {userEmbedding.map((v, i) => {
              const LABELS = ['tech', 'sport', 'pol', 'ent', 'sci', 'fin', 'cult', 'hlth'];
              const max = Math.max(...userEmbedding, 0.001);
              return (
                <div key={i} style={{ textAlign: 'center' }}>
                  <div style={{ width: 28, height: Math.max(4, (v / max) * 40), background: '#f97316', opacity: 0.6 + (v / max) * 0.4, marginBottom: 2 }} />
                  <div style={{ fontSize: 8, color: '#555', fontFamily: 'system-ui, sans-serif' }}>{LABELS[i]}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
