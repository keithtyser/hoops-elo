import type { ReactNode } from 'react';

interface KpiCardProps {
  label: string;
  value: string;
  sublabel?: string;
  icon?: ReactNode;
  accent?: 'default' | 'orange' | 'blue' | 'emerald';
}

const ACCENT_RING: Record<NonNullable<KpiCardProps['accent']>, string> = {
  default: 'text-slate-600 bg-slate-100 dark:bg-slate-800 dark:text-slate-300',
  orange: 'text-orange-600 bg-orange-50 dark:bg-orange-500/10 dark:text-orange-400',
  blue: 'text-blue-600 bg-blue-50 dark:bg-blue-500/10 dark:text-blue-400',
  emerald: 'text-emerald-600 bg-emerald-50 dark:bg-emerald-500/10 dark:text-emerald-400',
};

export function KpiCard({ label, value, sublabel, icon, accent = 'default' }: KpiCardProps) {
  return (
    <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-xs transition-colors dark:border-slate-800 dark:bg-[#111827]">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {label}
          </p>
          <p className="tabular-nums mt-1.5 text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
            {value}
          </p>
          {sublabel && (
            <p className="tabular-nums mt-0.5 truncate text-xs text-slate-500 dark:text-slate-400">
              {sublabel}
            </p>
          )}
        </div>
        {icon && (
          <span className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${ACCENT_RING[accent]}`}>
            {icon}
          </span>
        )}
      </div>
    </div>
  );
}
