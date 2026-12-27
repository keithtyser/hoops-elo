interface SparklineProps {
  values?: number[] | null;
  width?: number;
  height?: number;
}

export function Sparkline({ values, width = 76, height = 24 }: SparklineProps) {
  if (!values || values.length < 2) {
    return <span className="inline-block text-[11px] text-slate-400">—</span>;
  }

  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(max - min, 1);
  const padY = 3;
  const padX = 2;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const coords = values.map((v, i) => {
    const x = padX + (i / (values.length - 1)) * innerW;
    const y = padY + innerH - ((v - min) / range) * innerH;
    return [x, y] as const;
  });

  const d = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const delta = values[values.length - 1] - values[0];
  const stroke = delta > 0.5 ? '#16a34a' : delta < -0.5 ? '#dc2626' : '#64748b';
  const last = coords[coords.length - 1];

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className="overflow-visible"
      aria-hidden="true"
    >
      <path d={d} fill="none" stroke={stroke} strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" />
      <circle cx={last[0]} cy={last[1]} r={2.2} fill={stroke} />
    </svg>
  );
}
