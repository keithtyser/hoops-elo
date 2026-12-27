export function fmtNumber(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return val.toFixed(digits);
}

export function fmtSigned(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  if (Math.abs(val) < Math.pow(10, -digits) / 2) return (0).toFixed(digits);
  return `${val > 0 ? '+' : ''}${val.toFixed(digits)}`;
}

export function fmtPercent(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export function fmtUsd(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return val < -0.005 ? `-$${abs}` : `$${abs}`;
}

export function fmtSignedUsd(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  if (Math.abs(val) < Math.pow(10, -digits) / 2) {
    return `$${(0).toFixed(digits)}`;
  }
  const abs = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return val > 0 ? `+$${abs}` : `-$${abs}`;
}

export function fmtUtcTimestamp(isoString: string | null | undefined): string {
  if (!isoString) return '—';
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return isoString;
  const datePart = dt.toLocaleDateString('en-US', {
    month: 'short',
    day: 'numeric',
    timeZone: 'UTC',
  });
  const hh = String(dt.getUTCHours()).padStart(2, '0');
  const mm = String(dt.getUTCMinutes()).padStart(2, '0');
  return `${datePart}, ${hh}:${mm} UTC`;
}

export function fmtAmericanOdds(odds: number | null | undefined): string {
  if (odds === null || odds === undefined || Number.isNaN(odds)) return '—';
  if (odds > 0) return `+${Math.round(odds)}`;
  return `${Math.round(odds)}`;
}

export function fmtDecimalOdds(odds: number | null | undefined): string {
  if (odds === null || odds === undefined || Number.isNaN(odds)) return '—';
  return odds.toFixed(2);
}

/**
 * Positive spread means `home` is favored by `homeSpread` points.
 * Formats cleanly as e.g. "ILL -12.8", "MSU -3.5", or "PK".
 */
export function fmtFavoriteSpread(
  homeSpread: number | null | undefined,
  homeLabel: string,
  awayLabel: string,
  digits = 1
): string {
  if (homeSpread === null || homeSpread === undefined || Number.isNaN(homeSpread)) return '—';
  if (Math.abs(homeSpread) < 0.05) return 'PK';
  if (homeSpread > 0) {
    return `${homeLabel} -${homeSpread.toFixed(digits)}`;
  }
  return `${awayLabel} -${Math.abs(homeSpread).toFixed(digits)}`;
}

/** Format a team's own spread line where positive = team favored by X -> displays "-X". */
export function fmtTeamSpreadLine(teamSpread: number | null | undefined, digits = 1): string {
  if (teamSpread === null || teamSpread === undefined || Number.isNaN(teamSpread)) return '—';
  if (Math.abs(teamSpread) < 0.05) return 'PK';
  return teamSpread > 0 ? `-${teamSpread.toFixed(digits)}` : `+${Math.abs(teamSpread).toFixed(digits)}`;
}

export function fmtDateShort(isoDate: string | null | undefined): string {
  if (!isoDate) return '—';
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(isoDate);
  if (!match) return isoDate;
  const date = new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3]));
  return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

export function fmtTipoff(tipoffUtc: string | null | undefined, fallbackDate?: string): string {
  if (!tipoffUtc) return fmtDateShort(fallbackDate);
  const dt = new Date(tipoffUtc);
  if (Number.isNaN(dt.getTime())) return fmtDateShort(fallbackDate);
  return dt.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

export function fmtUpdatedRelative(isoString: string | null | undefined): string {
  if (!isoString) return '—';
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return isoString;
  const diffMin = Math.round((Date.now() - dt.getTime()) / 60000);
  if (diffMin >= 0 && diffMin < 2) return 'Just now';
  if (diffMin >= 2 && diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.round(diffMin / 60);
  if (diffHr >= 1 && diffHr < 48) return `${diffHr}h ago`;
  return dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

export function todayLocalDateKey(offsetDays = 0): string {
  const dt = new Date();
  dt.setDate(dt.getDate() + offsetDays);
  const y = dt.getFullYear();
  const m = String(dt.getMonth() + 1).padStart(2, '0');
  const d = String(dt.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

export function isValidImageUrl(url: string | null | undefined): boolean {
  if (!url) return false;
  return url.startsWith('https://') || url.startsWith('http://') || url.startsWith('/');
}

export function gradeAtsPick(
  pickSide: 'home' | 'away',
  pickType: 'spread' | 'ml',
  lineHomeSpread: number | null | undefined,
  homeScore: number | null | undefined,
  awayScore: number | null | undefined
): 'WIN' | 'LOSS' | 'PUSH' | 'PENDING' {
  if (homeScore === null || homeScore === undefined || awayScore === null || awayScore === undefined) {
    return 'PENDING';
  }
  const margin = homeScore - awayScore;
  if (pickType === 'ml') {
    if (margin === 0) return 'PUSH';
    const homeWon = margin > 0;
    return (pickSide === 'home' ? homeWon : !homeWon) ? 'WIN' : 'LOSS';
  }
  if (lineHomeSpread === null || lineHomeSpread === undefined || Number.isNaN(lineHomeSpread)) {
    return 'PENDING';
  }
  // lineHomeSpread > 0 means home is favored by X, so home covers if margin > X.
  const homeDiff = margin - lineHomeSpread;
  if (Math.abs(homeDiff) < 1e-6) return 'PUSH';
  const homeCovered = homeDiff > 0;
  return (pickSide === 'home' ? homeCovered : !homeCovered) ? 'WIN' : 'LOSS';
}
