'use client';

import type { ScoredPost } from '@/lib/algorithm';

interface Props {
  posts: ScoredPost[];
  stage: 'retrieved' | 'ranked';
}

const MEDIA_ICONS: Record<string, string> = {
  image: '🖼',
  video: '▶',
};

function AttentionMini({ weights }: { weights: number[] }) {
  const max = Math.max(...weights, 0.001);
  return (
    <div style={{ display: 'flex', gap: 1, alignItems: 'flex-end', height: 14 }}>
      {weights.map((w, i) => (
        <div
          key={i}
          style={{
            width: 6,
            height: Math.max(2, (w / max) * 12),
            background: '#f97316',
            opacity: 0.3 + (w / max) * 0.7,
          }}
        />
      ))}
    </div>
  );
}

function EngagementBars({ predictions }: { predictions: ScoredPost['engagementPredictions'] }) {
  const bars = [
    { label: 'fav', value: predictions.fav },
    { label: 'reply', value: predictions.reply },
    { label: 'rt', value: predictions.retweet },
    { label: 'dwell', value: predictions.dwell },
  ];
  const maxVal = Math.max(...bars.map((b) => b.value), 0.001);
  const barW = 40;
  const barMaxH = 30;
  const svgW = bars.length * (barW + 6);
  const svgH = barMaxH + 16;

  return (
    <svg width={svgW} height={svgH} style={{ overflow: 'visible' }}>
      {bars.map((bar, i) => {
        const barH = Math.max(2, (bar.value / 1) * barMaxH);
        const x = i * (barW + 6);
        const y = barMaxH - barH;
        return (
          <g key={bar.label}>
            <rect x={x} y={y} width={barW} height={barH} fill="#f97316" opacity={0.7 + (bar.value / maxVal) * 0.3} />
            <text x={x + barW / 2} y={barMaxH + 12} textAnchor="middle" fill="#555" fontSize={8} fontFamily="system-ui, sans-serif" letterSpacing="0.04em">
              {bar.label}
            </text>
            <text x={x + barW / 2} y={y - 3} textAnchor="middle" fill="#f97316" fontSize={8} fontFamily="system-ui, sans-serif">
              {bar.value.toFixed(2)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function SourceBadge({ source }: { source: ScoredPost['source'] }) {
  const isIn = source === 'in-network';
  return (
    <span
      style={{
        fontSize: 9,
        letterSpacing: '0.08em',
        padding: '2px 6px',
        border: isIn ? '1px solid #fff' : 'none',
        background: isIn ? 'transparent' : '#f97316',
        color: isIn ? '#fff' : '#000',
        fontFamily: 'system-ui, sans-serif',
        fontWeight: isIn ? 300 : 500,
        textTransform: 'uppercase',
        whiteSpace: 'nowrap',
      }}
    >
      {isIn ? 'IN-NETWORK' : 'OUT-OF-NETWORK'}
    </span>
  );
}

export default function FeedResult({ posts, stage }: Props) {
  if (posts.length === 0) {
    return (
      <div style={{ padding: '32px 16px', textAlign: 'center', color: '#444', fontFamily: 'system-ui, sans-serif', fontSize: 13 }}>
        No results. Run the pipeline to see results here.
      </div>
    );
  }

  return (
    <div style={{ fontFamily: 'system-ui, sans-serif', background: '#000' }}>
      {posts.map((post) => (
        <div
          key={post.id}
          style={{
            borderBottom: '1px solid #111',
            padding: '14px 16px',
          }}
        >
          {/* Top row: rank + source + author */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
            {/* Rank badge */}
            <div
              style={{
                width: 28,
                height: 28,
                background: '#f97316',
                color: '#000',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 13,
                fontWeight: 500,
                flexShrink: 0,
              }}
            >
              {post.rank}
            </div>

            <SourceBadge source={post.source} />

            <span style={{ color: '#f97316', fontSize: 12, fontWeight: 300 }}>@{post.authorHandle}</span>

            {/* Topic tag */}
            <span
              style={{
                fontSize: 9,
                color: '#555',
                border: '1px solid #222',
                padding: '1px 6px',
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
              }}
            >
              {post.topic}
            </span>

            {/* Media icon */}
            {post.mediaType !== 'none' && (
              <span style={{ fontSize: 13, marginLeft: 'auto', color: '#555' }}>
                {MEDIA_ICONS[post.mediaType]}
              </span>
            )}
          </div>

          {/* Content */}
          <div
            style={{
              color: '#ccc',
              fontSize: 13,
              lineHeight: 1.5,
              fontWeight: 300,
              marginBottom: 10,
              marginLeft: 38,
            }}
          >
            {post.content}
          </div>

          {/* Scores row */}
          <div style={{ marginLeft: 38, display: 'flex', alignItems: 'flex-start', gap: 20, flexWrap: 'wrap' }}>
            {stage === 'retrieved' && (
              <div>
                <div style={{ fontSize: 9, color: '#555', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 2 }}>
                  Cosine Similarity
                </div>
                <div style={{ fontSize: 20, color: '#f97316', fontWeight: 200, letterSpacing: '-0.02em' }}>
                  {post.retrievalScore.toFixed(3)}
                </div>
              </div>
            )}

            {stage === 'ranked' && (
              <>
                <div>
                  <div style={{ fontSize: 9, color: '#555', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 2 }}>
                    Ranker Score
                  </div>
                  <div style={{ fontSize: 20, color: '#f97316', fontWeight: 200, letterSpacing: '-0.02em' }}>
                    {post.rankerScore.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 9, color: '#555', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 4 }}>
                    Engagement Predictions
                  </div>
                  <EngagementBars predictions={post.engagementPredictions} />
                </div>
              </>
            )}

            {/* Attention weights mini viz */}
            <div style={{ marginLeft: 'auto' }}>
              <div style={{ fontSize: 9, color: '#555', letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 3 }}>
                Attention
              </div>
              <AttentionMini weights={post.attentionWeights} />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
