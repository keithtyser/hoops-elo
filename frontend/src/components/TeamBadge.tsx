import { useState } from 'react';
import { isValidImageUrl } from '../utils/format';

interface TeamBadgeProps {
  name: string;
  abbrev?: string | null;
  logo?: string | null;
  color?: string | null;
  size?: 'xs' | 'sm' | 'md' | 'lg' | 'xl';
  className?: string;
}

const SIZE_CLASSES: Record<NonNullable<TeamBadgeProps['size']>, string> = {
  xs: 'h-5 w-5 text-[9px]',
  sm: 'h-7 w-7 text-[10px]',
  md: 'h-9 w-9 text-xs',
  lg: 'h-12 w-12 text-sm',
  xl: 'h-16 w-16 text-lg',
};

export function TeamBadge({
  name,
  abbrev,
  logo,
  color,
  size = 'sm',
  className = '',
}: TeamBadgeProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const showLogo = isValidImageUrl(logo) && !imgFailed;
  const label = (abbrev || name.slice(0, 3)).slice(0, 3).toUpperCase();
  const safeColor = color && /^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/.test(color) ? color : '#334155';

  if (showLogo) {
    return (
      <span
        className={`inline-flex shrink-0 items-center justify-center overflow-hidden rounded-full bg-white p-0.5 ring-1 ring-slate-200 dark:bg-slate-800 dark:ring-slate-700 ${SIZE_CLASSES[size]} ${className}`}
      >
        <img
          src={logo ?? undefined}
          alt={name}
          loading="lazy"
          onError={() => setImgFailed(true)}
          className="h-full w-full object-contain"
        />
      </span>
    );
  }

  return (
    <span
      className={`inline-flex shrink-0 items-center justify-center rounded-full font-bold tracking-tight text-white shadow-xs ring-1 ring-black/10 ${SIZE_CLASSES[size]} ${className}`}
      style={{ backgroundColor: safeColor }}
      aria-label={name}
    >
      {label}
    </span>
  );
}
