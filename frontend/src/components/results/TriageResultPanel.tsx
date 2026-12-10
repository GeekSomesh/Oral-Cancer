import { AlertTriangle, Info, Printer, RefreshCw, ShieldAlert } from 'lucide-react';
import type { AssessmentRecord, TriageReason } from '../../types/triage';
import { TriageBadge, formatTriageReason } from '../shared/TriageBadge';
import { TechnicalDetails } from './TechnicalDetails';

interface TriageResultPanelProps {
  record: AssessmentRecord;
  onPrint: () => void;
  onResetForNew: () => void;
}

const BANNER_THEME = {
  RED: {
    container: 'border-triage-red-border bg-triage-red-bg',
    accentBar: 'bg-triage-red',
    heading: 'text-triage-red-ink',
  },
  AMBER: {
    container: 'border-triage-amber-border bg-triage-amber-bg',
    accentBar: 'bg-triage-amber',
    heading: 'text-triage-amber-ink',
  },
  GREEN: {
    container: 'border-triage-green-border bg-triage-green-bg',
    accentBar: 'bg-triage-green',
    heading: 'text-triage-green-ink',
  },
} as const;

function getReasonExplanation(
  reason: TriageReason,
  isSimulated: boolean
): {
  title: string;
  body: string;
  recommendRetake: boolean;
} {
  const prefix = isSimulated ? 'Simulated scenario: ' : '';
  switch (reason) {
    case 'high_model_score':
      return {
        title: `${prefix}Elevated malignant-like pattern score`,
        body: isSimulated
          ? 'In this simulated RED scenario, an accepted oral photograph scores at or above the referral cut-off (>= 0.4178) on the 15-network research ensemble. This is a screening triage flag only — it is not a confirmed cancer diagnosis.'
          : 'The accepted oral photograph scored at or above the RED referral cut-off (>= 0.4178) on the 15-network research ensemble. This is a screening triage flag only — it is not a confirmed cancer diagnosis.',
        recommendRetake: false,
      };
    case 'poor_image_quality':
      return {
        title: `${prefix}Image quality gate did not pass`,
        body: isSimulated
          ? 'In this simulated AMBER scenario, automated quality checks flag capture issues (such as low resolution, under/over-exposure, haze, blur, or missing colour). Because poor image quality degrades reliability, a better photograph is needed before relying on any score.'
          : 'Automated quality checks flagged technical capture issues (such as low resolution, under/over-exposure, haze, blur, or missing colour). Because poor image quality degrades reliability, a better photograph is needed before relying on any score.',
        recommendRetake: true,
      };
    case 'not_an_oral_cavity_image':
      return {
        title: `${prefix}Photograph does not match oral-cavity reference images`,
        body: isSimulated
          ? 'In this simulated AMBER scenario, DINOv2 embedding similarity to the 2,580 reference oral photographs falls below the 0.6696 acceptance threshold, indicating the input does not appear suitable for this oral-cavity model.'
          : 'DINOv2 embedding similarity to the 2,580 reference oral photographs fell below the 0.6696 acceptance threshold. The input does not appear suitable for this oral-cavity model.',
        recommendRetake: true,
      };
    case 'uncertain_model_output':
      return {
        title: `${prefix}Model score lies in the uncertain zone`,
        body: isSimulated
          ? 'In this simulated AMBER scenario, the calibrated score falls between the GREEN (< 0.0522) and RED (>= 0.4178) cut-offs where the model is not confident either way — recommending expert clinical review rather than assuming a camera retake will resolve uncertainty.'
          : 'The photograph passed quality and oral-image checks, but the calibrated score falls between the GREEN (< 0.0522) and RED (>= 0.4178) cut-offs. The model could not separate this appearance confidently either way — request expert clinical review rather than assuming a camera retake will resolve uncertainty.',
        recommendRetake: false,
      };
    case 'unreadable_image':
      return {
        title: `${prefix}Image file could not be decoded`,
        body: isSimulated
          ? 'In this simulated AMBER scenario, the file could not be read or decoded as a valid raster photograph, so no quality measurements or ensemble score could be produced.'
          : 'The uploaded file could not be read or decoded as a valid raster photograph. No quality measurements or ensemble score could be produced.',
        recommendRetake: true,
      };
    case 'low_model_score':
      return {
        title: `${prefix}Lower model score on an accepted photograph`,
        body: isSimulated
          ? 'In this simulated GREEN scenario, the calibrated score falls below the GREEN threshold (< 0.0522). This reflects a low prototype score only and does NOT rule out oral cancer or other oral lesions.'
          : 'The photograph passed image-quality and oral-cavity checks and scored below the GREEN threshold (< 0.0522). This reflects a low prototype score only and does NOT rule out oral cancer or other oral lesions.',
        recommendRetake: false,
      };
  }
}

export function TriageResultPanel({
  record,
  onPrint,
  onResetForNew,
}: TriageResultPanelProps) {
  const { response } = record;
  const theme = BANNER_THEME[response.indicator];
  const reasonInfo = getReasonExplanation(
    response.reason,
    record.inferenceSource === 'mock-simulation'
  );

  return (
    <section aria-live="polite" aria-label="Research triage result" className="space-y-4">
      {/* Primary Triage Decision Card */}
      <div className="overflow-hidden rounded-md border border-border bg-surface">
        <div className={`h-1.5 w-full ${theme.accentBar}`} aria-hidden="true" />

        <div className="p-5 space-y-4">
          {/* Simulation provenance + Reference */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono text-[11px] text-ink-muted">
              ID: <span className="text-ink-secondary">{record.id}</span>
              {record.referenceId ? ` · Ref: ${record.referenceId}` : ''}
            </span>
            <span className="rounded border border-border bg-surface-subtle px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-secondary">
              {record.inferenceSource === 'mock-simulation' ? 'Simulated Result' : 'Live Inference'}
            </span>
          </div>

          {/* Indicator + Required Response */}
          <div className={`rounded border p-4 ${theme.container}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <TriageBadge indicator={response.indicator} size="lg" />
              <span className="font-mono text-[11px] text-ink-secondary">
                {formatTriageReason(response.reason)}
              </span>
            </div>

            <div className="mt-3 space-y-1">
              <p className="text-xs font-medium uppercase tracking-wider text-ink-secondary">
                {response.research_meaning}
              </p>
              <p className={`text-base font-semibold leading-snug ${theme.heading}`}>
                {response.required_response}
              </p>
            </div>
          </div>

          {/* Subtype / Reason Explanation */}
          <div className="rounded border border-border bg-canvas/50 px-3.5 py-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-secondary">
              {reasonInfo.title}
            </h3>
            <p className="mt-1 text-sm leading-relaxed text-ink">{reasonInfo.body}</p>
          </div>

          {/* Explicit GREEN Non-Reassurance Limitation */}
          {response.indicator === 'GREEN' && (
            <div className="flex items-start gap-2.5 rounded border border-border-strong bg-surface-subtle px-3.5 py-3 text-xs text-ink">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-ink" aria-hidden="true" />
              <div className="space-y-1">
                <p className="font-semibold">
                  Important limitation: GREEN does not mean healthy or cancer-free
                </p>
                <p className="leading-relaxed text-ink-secondary">
                  A GREEN result does not establish that the mouth is healthy or that oral cancer or
                  other oral conditions are absent. It should not replace clinical assessment. In
                  repository testing, <strong>73.4%</strong> of 1,406 oral potentially malignant
                  disorder (OPMD) photographs also scored GREEN.
                </p>
              </div>
            </div>
          )}

          {/* Image Issues (AMBER Quality / OOD / Unreadable) */}
          {response.image_issues.length > 0 && (
            <div className="rounded border border-triage-amber-border bg-triage-amber-bg/60 px-3.5 py-3">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-triage-amber-ink">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Detected image issues</span>
              </h3>
              <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-triage-amber-ink list-disc pl-4">
                {response.image_issues.map((issue) => (
                  <li key={issue}>{issue}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Practical Guidance */}
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-secondary">
              Recommended next steps
            </h3>
            <ul className="mt-2 space-y-2 text-sm leading-relaxed text-ink list-disc pl-5">
              {response.guidance.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ul>
          </div>

          {/* Actions */}
          <div className="flex flex-wrap items-center gap-2.5 border-t border-border pt-4">
            <button
              type="button"
              onClick={onResetForNew}
              className="inline-flex items-center gap-1.5 rounded bg-accent px-3.5 py-2 text-xs font-medium text-white hover:bg-accent-hover transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {reasonInfo.recommendRetake
                  ? 'Upload / Retake Another Photo'
                  : 'Assess Another Photograph'}
              </span>
            </button>

            <button
              type="button"
              onClick={onPrint}
              className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-3.5 py-2 text-xs font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink transition-colors"
            >
              <Printer className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Print Research Summary</span>
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible Technical Assessment Details */}
      <TechnicalDetails record={record} />

      {/* Mandatory Prototype Disclaimer */}
      <aside
        aria-label="Research prototype disclaimer"
        className="flex items-start gap-2.5 rounded-md border border-border bg-surface px-4 py-3 text-xs leading-relaxed text-ink-secondary"
      >
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
        <p>{response.disclaimer}</p>
      </aside>
    </section>
  );
}
