import { AlertTriangle, CircleDot, OctagonAlert } from 'lucide-react';
import type { TriageIndicator, TriageReason } from '../../types/triage';

interface TriageBadgeProps {
  indicator: TriageIndicator;
  size?: 'sm' | 'md' | 'lg';
}

const BADGE_STYLES: Record<
  TriageIndicator,
  { container: string; dot: string; label: string; Icon: typeof OctagonAlert }
> = {
  RED: {
    container:
      'bg-triage-red-bg text-triage-red-ink border-triage-red-border',
    dot: 'bg-triage-red',
    label: 'RED · Referral Flag',
    Icon: OctagonAlert,
  },
  AMBER: {
    container:
      'bg-triage-amber-bg text-triage-amber-ink border-triage-amber-border',
    dot: 'bg-triage-amber',
    label: 'AMBER · Recapture / Review',
    Icon: AlertTriangle,
  },
  GREEN: {
    container:
      'bg-triage-green-bg text-triage-green-ink border-triage-green-border',
    dot: 'bg-triage-green',
    label: 'GREEN · Low Model Score',
    Icon: CircleDot,
  },
};

export function TriageBadge({ indicator, size = 'md' }: TriageBadgeProps) {
  const cfg = BADGE_STYLES[indicator];
  const Icon = cfg.Icon;

  const sizeClasses =
    size === 'sm'
      ? 'px-2 py-0.5 text-xs gap-1.5'
      : size === 'lg'
        ? 'px-3 py-1.5 text-sm gap-2 font-semibold'
        : 'px-2.5 py-1 text-xs gap-1.5 font-semibold';

  return (
    <span
      className={`inline-flex items-center rounded border font-mono uppercase tracking-wide ${cfg.container} ${sizeClasses}`}
    >
      <Icon className={size === 'lg' ? 'h-4 w-4 shrink-0' : 'h-3.5 w-3.5 shrink-0'} aria-hidden="true" />
      <span>{cfg.label}</span>
    </span>
  );
}

const REASON_LABELS: Record<TriageReason, string> = {
  high_model_score: 'High model score (above RED cut-off)',
  uncertain_model_output: 'Uncertain model output (between cut-offs)',
  low_model_score: 'Low model score (below GREEN cut-off)',
  poor_image_quality: 'Image quality gate failed',
  not_an_oral_cavity_image: 'Out-of-distribution (non-oral image)',
  unreadable_image: 'Unreadable or corrupted image file',
};

export function formatTriageReason(reason: TriageReason): string {
  return REASON_LABELS[reason] ?? reason;
}
