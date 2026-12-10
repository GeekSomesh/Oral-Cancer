import { Check, Loader2, XCircle } from 'lucide-react';
import { PIPELINE_STAGES } from '../../data/modelSpecs';

interface AssessmentProgressProps {
  currentStageIndex: number;
  onCancel: () => void;
}

export function AssessmentProgress({ currentStageIndex, onCancel }: AssessmentProgressProps) {
  return (
    <section
      aria-live="polite"
      aria-label="Simulated assessment progress"
      className="rounded-md border border-border bg-surface p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
        <div>
          <span className="font-mono text-[11px] uppercase tracking-wider text-accent">
            Simulated Pipeline · Demo Mode
          </span>
          <h2 className="mt-0.5 text-base font-semibold text-ink">
            Running simulated research triage
          </h2>
        </div>

        <button
          type="button"
          onClick={onCancel}
          className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-2.5 py-1.5 text-xs font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink"
        >
          <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Cancel</span>
        </button>
      </div>

      <p className="mt-3 text-xs leading-relaxed text-ink-secondary">
        Simulating the multi-stage inference flow from <code className="font-mono">src/triage.py</code>.
        No live model inference is executing in this frontend-only phase.
      </p>

      <ol className="mt-4 space-y-2.5">
        {PIPELINE_STAGES.map((stage, idx) => {
          const done = idx < currentStageIndex;
          const active = idx === currentStageIndex;

          return (
            <li
              key={stage.id}
              className={`flex items-start gap-3 rounded border px-3 py-2.5 transition-colors ${
                active
                  ? 'border-accent/40 bg-accent-soft/45'
                  : done
                    ? 'border-border bg-canvas/40'
                    : 'border-border/70 bg-surface opacity-65'
              }`}
            >
              <div className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-border-strong bg-surface">
                {done ? (
                  <Check className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
                ) : active ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" aria-hidden="true" />
                ) : (
                  <span className="font-mono text-[10px] text-ink-muted">{idx + 1}</span>
                )}
              </div>
              <div className="min-w-0">
                <p className={`text-xs font-semibold ${active ? 'text-accent' : 'text-ink'}`}>
                  {stage.label}
                </p>
                <p className="mt-0.5 text-[11px] leading-relaxed text-ink-muted">
                  {stage.detail}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
