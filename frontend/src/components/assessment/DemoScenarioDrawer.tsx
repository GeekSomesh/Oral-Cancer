import { Play, SlidersHorizontal, X } from 'lucide-react';
import { MOCK_SCENARIOS } from '../../data/mockFixtures';
import type { MockScenarioId } from '../../types/triage';

interface DemoScenarioDrawerProps {
  open: boolean;
  selectedScenario: MockScenarioId;
  onSelectScenario: (id: MockScenarioId) => void;
  onRunScenarioSample: (id: MockScenarioId) => void;
  onClose: () => void;
}

export function DemoScenarioDrawer({
  open,
  selectedScenario,
  onSelectScenario,
  onRunScenarioSample,
  onClose,
}: DemoScenarioDrawerProps) {
  if (!open) return null;

  return (
    <aside
      aria-label="Developer mock scenario controls"
      className="no-print mb-5 rounded-md border border-border-strong bg-surface p-4"
    >
      <div className="flex items-start justify-between gap-3 border-b border-border pb-3">
        <div>
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-accent">
            <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Developer Simulation Controls</span>
          </div>
          <p className="mt-1 text-xs text-ink-secondary">
            Choose which mock fixture from <code className="font-mono">src/triage.py</code> is
            returned when running a simulated assessment, or launch a one-click sample inspection.
          </p>
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close developer scenario controls"
          className="rounded border border-border p-1 text-ink-muted hover:bg-surface-subtle hover:text-ink"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {MOCK_SCENARIOS.map((sc) => {
          const active = selectedScenario === sc.id;
          return (
            <div
              key={sc.id}
              className={`flex flex-col justify-between rounded border p-3 text-xs transition-colors ${
                active
                  ? 'border-accent bg-accent-soft/45'
                  : 'border-border bg-canvas/50 hover:border-border-strong'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-ink">{sc.label}</span>
                  <input
                    type="radio"
                    name="mock-scenario"
                    checked={active}
                    onChange={() => onSelectScenario(sc.id)}
                    aria-label={`Select ${sc.label}`}
                    className="accent-accent"
                  />
                </div>
                <p className="mt-1 font-mono text-[10px] text-ink-muted">{sc.reason}</p>
                <p className="mt-1.5 leading-relaxed text-ink-secondary">{sc.description}</p>
              </div>

              <button
                type="button"
                onClick={() => onRunScenarioSample(sc.id)}
                className="mt-3 inline-flex items-center justify-center gap-1.5 rounded border border-border-strong bg-surface px-2.5 py-1.5 font-mono text-[11px] font-medium text-ink hover:bg-surface-subtle"
              >
                <Play className="h-3 w-3" aria-hidden="true" />
                <span>Inspect Fixture</span>
              </button>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
