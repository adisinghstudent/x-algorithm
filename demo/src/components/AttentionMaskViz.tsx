'use client';

interface Props {
  seqLen?: number;
  candidateStartOffset?: number;
  title?: string;
}

export default function AttentionMaskViz({
  seqLen = 20,
  candidateStartOffset = 12,
  title = 'Recsys Attention Mask',
}: Props) {
  const cellSize = 22;
  const labelWidth = 80;
  const labelHeight = 60;
  const svgWidth = labelWidth + seqLen * cellSize;
  const svgHeight = labelHeight + seqLen * cellSize;

  const cells: React.ReactNode[] = [];

  for (let row = 0; row < seqLen; row++) {
    for (let col = 0; col < seqLen; col++) {
      const x = labelWidth + col * cellSize;
      const y = labelHeight + row * cellSize;

      const isHistoryRow = row < candidateStartOffset;
      const isHistoryCol = col < candidateStartOffset;
      const isCandidateRow = !isHistoryRow;
      const isCandidateCol = !isHistoryCol;

      let fill: string;
      let opacity = 1;

      if (isHistoryRow && isHistoryCol) {
        // Causal lower-triangle for user+history
        if (col <= row) {
          const progress = row / (candidateStartOffset - 1);
          opacity = 0.35 + progress * 0.65;
          fill = `rgba(249,115,22,${opacity})`;
        } else {
          // Masked future
          fill = '#050505';
        }
      } else if (isCandidateRow && isCandidateCol) {
        // Candidate-to-candidate: only diagonal allowed
        if (col === row) {
          fill = '#f97316';
        } else {
          fill = '#1a1a1a';
        }
      } else if (isHistoryRow && isCandidateCol) {
        // History rows cannot attend to candidate cols
        fill = '#050505';
      } else {
        // Candidate rows CAN attend to history cols (dense)
        if (col < candidateStartOffset) {
          const progress = col / (candidateStartOffset - 1);
          opacity = 0.25 + progress * 0.35;
          fill = `rgba(249,115,22,${opacity})`;
        } else {
          fill = '#050505';
        }
      }

      cells.push(
        <rect
          key={`${row}-${col}`}
          x={x + 1}
          y={y + 1}
          width={cellSize - 2}
          height={cellSize - 2}
          fill={fill}
        />,
      );
    }
  }

  // Row labels
  const rowLabels: React.ReactNode[] = [];
  // User+History bracket
  rowLabels.push(
    <text
      key="row-history-label"
      x={labelWidth - 4}
      y={labelHeight + (candidateStartOffset * cellSize) / 2}
      fill="#888"
      fontSize={9}
      fontFamily="system-ui, sans-serif"
      textAnchor="end"
      dominantBaseline="middle"
      transform={`rotate(-90, ${labelWidth - 4}, ${labelHeight + (candidateStartOffset * cellSize) / 2})`}
    >
      User+History
    </text>,
  );
  rowLabels.push(
    <text
      key="row-candidates-label"
      x={labelWidth - 4}
      y={labelHeight + candidateStartOffset * cellSize + ((seqLen - candidateStartOffset) * cellSize) / 2}
      fill="#888"
      fontSize={9}
      fontFamily="system-ui, sans-serif"
      textAnchor="end"
      dominantBaseline="middle"
      transform={`rotate(-90, ${labelWidth - 4}, ${
        labelHeight + candidateStartOffset * cellSize + ((seqLen - candidateStartOffset) * cellSize) / 2
      })`}
    >
      Candidates
    </text>,
  );

  // Column labels
  const colLabels: React.ReactNode[] = [];
  colLabels.push(
    <text
      key="col-history-label"
      x={labelWidth + (candidateStartOffset * cellSize) / 2}
      y={labelHeight - 6}
      fill="#888"
      fontSize={9}
      fontFamily="system-ui, sans-serif"
      textAnchor="middle"
      dominantBaseline="auto"
    >
      User+History
    </text>,
  );
  colLabels.push(
    <text
      key="col-candidates-label"
      x={labelWidth + candidateStartOffset * cellSize + ((seqLen - candidateStartOffset) * cellSize) / 2}
      y={labelHeight - 6}
      fill="#888"
      fontSize={9}
      fontFamily="system-ui, sans-serif"
      textAnchor="middle"
      dominantBaseline="auto"
    >
      Candidates
    </text>,
  );

  // Bracket lines
  const bracketColor = '#333';
  const hBrackets = [
    // history row bracket
    <line key="hl1" x1={labelWidth - 16} y1={labelHeight} x2={labelWidth - 16} y2={labelHeight + candidateStartOffset * cellSize} stroke={bracketColor} strokeWidth={1} />,
    <line key="hl2" x1={labelWidth - 16} y1={labelHeight} x2={labelWidth - 10} y2={labelHeight} stroke={bracketColor} strokeWidth={1} />,
    <line key="hl3" x1={labelWidth - 16} y1={labelHeight + candidateStartOffset * cellSize} x2={labelWidth - 10} y2={labelHeight + candidateStartOffset * cellSize} stroke={bracketColor} strokeWidth={1} />,
    // candidate row bracket
    <line key="cl1" x1={labelWidth - 16} y1={labelHeight + candidateStartOffset * cellSize} x2={labelWidth - 16} y2={labelHeight + seqLen * cellSize} stroke={bracketColor} strokeWidth={1} />,
    <line key="cl2" x1={labelWidth - 16} y1={labelHeight + candidateStartOffset * cellSize} x2={labelWidth - 10} y2={labelHeight + candidateStartOffset * cellSize} stroke={bracketColor} strokeWidth={1} />,
    <line key="cl3" x1={labelWidth - 16} y1={labelHeight + seqLen * cellSize} x2={labelWidth - 10} y2={labelHeight + seqLen * cellSize} stroke={bracketColor} strokeWidth={1} />,
  ];

  return (
    <div style={{ background: '#000', display: 'inline-block' }}>
      <div
        style={{
          color: '#fff',
          fontFamily: 'system-ui, sans-serif',
          fontSize: 13,
          fontWeight: 300,
          letterSpacing: '0.08em',
          textTransform: 'uppercase',
          padding: '12px 0 4px 0',
          textAlign: 'center',
        }}
      >
        {title}
      </div>
      <svg
        width={svgWidth}
        height={svgHeight}
        style={{ display: 'block', background: '#000' }}
      >
        {hBrackets}
        {rowLabels}
        {colLabels}
        {cells}
        {/* Divider lines */}
        <line
          x1={labelWidth + candidateStartOffset * cellSize}
          y1={labelHeight}
          x2={labelWidth + candidateStartOffset * cellSize}
          y2={labelHeight + seqLen * cellSize}
          stroke="#333"
          strokeWidth={1}
          strokeDasharray="3 2"
        />
        <line
          x1={labelWidth}
          y1={labelHeight + candidateStartOffset * cellSize}
          x2={labelWidth + seqLen * cellSize}
          y2={labelHeight + candidateStartOffset * cellSize}
          stroke="#333"
          strokeWidth={1}
          strokeDasharray="3 2"
        />
      </svg>
      {/* Legend */}
      <div
        style={{
          display: 'flex',
          gap: 16,
          padding: '8px 0',
          fontFamily: 'system-ui, sans-serif',
          fontSize: 10,
          color: '#888',
          letterSpacing: '0.04em',
        }}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <span style={{ width: 12, height: 12, background: '#f97316', display: 'inline-block' }} />
          attended
        </span>
        <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <span style={{ width: 12, height: 12, background: '#1a1a1a', display: 'inline-block' }} />
          masked
        </span>
        <span style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
          <span style={{ width: 12, height: 12, background: '#050505', display: 'inline-block' }} />
          blocked
        </span>
      </div>
    </div>
  );
}
