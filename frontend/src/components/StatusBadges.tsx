import { AlertTriangle, CheckCircle2, Cloud, Cpu, FlaskConical, ShieldAlert, ShieldCheck } from 'lucide-react';
import { formatPercent, getProviderKind, getSearchModeLabel, toPercentValue } from '../utils/format';

export function ProviderBadge({ provider, isLocal }: { provider: string; isLocal?: boolean }) {
  const kind = getProviderKind(provider, isLocal);

  if (kind === 'local') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
        <Cpu className="h-3 w-3" />
        Local
      </span>
    );
  }

  if (kind === 'mock') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
        <FlaskConical className="h-3 w-3" />
        Mock
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-brand-50 px-2 py-0.5 text-[11px] font-medium text-brand-700 ring-1 ring-inset ring-brand-600/20">
      <Cloud className="h-3 w-3" />
      API
    </span>
  );
}

export function SearchModeBadge({ mode }: { mode: string }) {
  const colors =
    mode === 'hybrid'
      ? 'bg-brand-50 text-brand-700 ring-brand-600/20'
      : mode === 'vector'
        ? 'bg-sky-50 text-sky-700 ring-sky-600/20'
        : 'bg-slate-100 text-slate-700 ring-slate-500/20';

  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${colors}`}
    >
      {getSearchModeLabel(mode)}
    </span>
  );
}

export function ScorePill({
  value,
  invert = false,
  decimals = 1,
}: {
  value: number;
  invert?: boolean;
  decimals?: number;
}) {
  const pct = toPercentValue(value);
  let tone = 'bg-emerald-50 text-emerald-700 ring-emerald-600/20';

  if (invert) {
    if (pct >= 20) tone = 'bg-rose-50 text-rose-700 ring-rose-600/20';
    else if (pct > 0) tone = 'bg-amber-50 text-amber-700 ring-amber-600/20';
  } else {
    if (pct < 55) tone = 'bg-rose-50 text-rose-700 ring-rose-600/20';
    else if (pct < 80) tone = 'bg-amber-50 text-amber-700 ring-amber-600/20';
  }

  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-semibold tabular-nums ring-1 ring-inset ${tone}`}
    >
      {formatPercent(value, decimals)}
    </span>
  );
}

export function HallucinationBadge({
  detected,
  falseAbstention = false,
}: {
  detected: boolean;
  falseAbstention?: boolean;
}) {
  if (detected) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
        <ShieldAlert className="h-3.5 w-3.5" />
        Alucinación
      </span>
    );
  }
  if (falseAbstention) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
        <AlertTriangle className="h-3.5 w-3.5" />
        Falsa abstención
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
      <ShieldCheck className="h-3.5 w-3.5" />
      Grounded
    </span>
  );
}

export function RunStatusBadge({ status }: { status: string }) {
  const s = status.toLowerCase();
  if (s === 'completed' || s === 'done' || s === 'success') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
        <CheckCircle2 className="h-3 w-3" />
        Completado
      </span>
    );
  }
  if (s === 'failed' || s === 'error') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-xs font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
        <AlertTriangle className="h-3 w-3" />
        Error
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-500" />
      {status}
    </span>
  );
}
