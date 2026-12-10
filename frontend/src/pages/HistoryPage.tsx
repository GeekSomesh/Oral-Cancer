import { useMemo, useState } from 'react';
import { Clock, ExternalLink, Info, Search, Trash2 } from 'lucide-react';
import { TriageBadge, formatTriageReason } from '../components/shared/TriageBadge';
import type { AssessmentRecord, TriageIndicator } from '../types/triage';
import { formatBytes, formatTimestamp } from '../utils/fileValidation';

interface HistoryPageProps {
  records: AssessmentRecord[];
  persistEnabled: boolean;
  onOpenRecord: (record: AssessmentRecord) => void;
  onDeleteRecord: (id: string) => void;
  onClearHistory: () => void;
  onStartNewAssessment: () => void;
}

export function HistoryPage({
  records,
  persistEnabled,
  onOpenRecord,
  onDeleteRecord,
  onClearHistory,
  onStartNewAssessment,
}: HistoryPageProps) {
  const [filterIndicator, setFilterIndicator] = useState<'ALL' | TriageIndicator>('ALL');
  const [query, setQuery] = useState('');
  const [confirmClear, setConfirmClear] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return records.filter((rec) => {
      if (filterIndicator !== 'ALL' && rec.response.indicator !== filterIndicator) {
        return false;
      }
      if (!q) return true;
      return (
        rec.fileName.toLowerCase().includes(q) ||
        rec.id.toLowerCase().includes(q) ||
        (rec.referenceId ?? '').toLowerCase().includes(q) ||
        rec.response.reason.toLowerCase().includes(q)
      );
    });
  }, [records, filterIndicator, query]);

  return (
    <div className="no-print space-y-5">
      <div className="flex flex-col gap-3 border-b border-border pb-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-serif text-2xl sm:text-[28px] font-medium tracking-tight text-ink">
            Session &amp; Demo History
          </h1>
          <p className="mt-1 text-sm text-ink-secondary">
            Non-identifying summary log of simulated assessments run in this browser.
          </p>
        </div>

        {records.length > 0 && (
          <div className="flex items-center gap-2">
            {confirmClear ? (
              <div className="inline-flex items-center gap-2 rounded border border-triage-red-border bg-triage-red-bg px-3 py-1.5 text-xs">
                <span className="font-medium text-triage-red-ink">Clear all records?</span>
                <button
                  type="button"
                  onClick={() => {
                    onClearHistory();
                    setConfirmClear(false);
                  }}
                  className="rounded bg-triage-red px-2 py-0.5 font-medium text-white"
                >
                  Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="text-ink-secondary hover:text-ink"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-3 py-1.5 text-xs font-medium text-ink-secondary hover:border-triage-red-border hover:bg-triage-red-bg hover:text-triage-red-ink"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Clear Demo History</span>
              </button>
            )}
          </div>
        )}
      </div>

      {/* Explicit Storage & Privacy Notice */}
      <div className="flex items-start gap-2.5 rounded-md border border-border bg-surface px-4 py-3 text-xs leading-relaxed text-ink-secondary">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
        <div>
          <p className="font-medium text-ink">
            Demo records only — not clinical or medical records
          </p>
          <p className="mt-0.5">
            {persistEnabled
              ? 'Non-identifying metadata (reference ID, filename, timestamp, and simulated triage result) is stored in your browser’s localStorage. Uploaded photographs are never stored.'
              : 'Local persistence is disabled in Settings; records exist only in current tab memory and clear on reload.'}
          </p>
        </div>
      </div>

      {records.length === 0 ? (
        <div className="rounded-md border border-border bg-surface p-10 text-center">
          <Clock className="mx-auto h-8 w-8 text-ink-muted" aria-hidden="true" />
          <h2 className="mt-3 text-base font-semibold text-ink">No assessments recorded yet</h2>
          <p className="mt-1 text-sm text-ink-secondary">
            Run a simulated research assessment on an oral photograph to inspect it here.
          </p>
          <button
            type="button"
            onClick={onStartNewAssessment}
            className="mt-5 inline-flex items-center rounded bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-accent-hover"
          >
            Go to New Assessment
          </button>
        </div>
      ) : (
        <>
          {/* Filter & Search Bar */}
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="inline-flex rounded border border-border bg-surface p-0.5 self-start">
              {(['ALL', 'RED', 'AMBER', 'GREEN'] as const).map((ind) => (
                <button
                  key={ind}
                  type="button"
                  onClick={() => setFilterIndicator(ind)}
                  className={`rounded-sm px-3 py-1 font-mono text-xs transition-colors ${
                    filterIndicator === ind
                      ? 'bg-accent text-white'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  {ind}
                </button>
              ))}
            </div>

            <div className="relative w-full sm:w-72">
              <Search
                className="pointer-events-none absolute left-2.5 top-2 h-4 w-4 text-ink-muted"
                aria-hidden="true"
              />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter by filename or reference ID…"
                aria-label="Filter assessment history"
                className="w-full rounded border border-border-strong bg-surface py-1.5 pl-8 pr-3 text-xs text-ink placeholder:text-ink-muted focus:border-accent"
              />
            </div>
          </div>

          {/* Records Table / List */}
          {filtered.length === 0 ? (
            <div className="rounded-md border border-border bg-surface p-8 text-center text-sm text-ink-secondary">
              No records match the current filter.
            </div>
          ) : (
            <div className="overflow-hidden rounded-md border border-border bg-surface">
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-border bg-canvas/70 font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                      <th className="px-4 py-2.5 font-medium">Indicator</th>
                      <th className="px-4 py-2.5 font-medium">Reference / ID</th>
                      <th className="px-4 py-2.5 font-medium">File</th>
                      <th className="px-4 py-2.5 font-medium">Reason</th>
                      <th className="px-4 py-2.5 font-medium">Timestamp</th>
                      <th className="px-4 py-2.5 font-medium text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {filtered.map((rec) => (
                      <tr key={rec.id} className="hover:bg-canvas/50">
                        <td className="px-4 py-3 whitespace-nowrap">
                          <TriageBadge indicator={rec.response.indicator} size="sm" />
                        </td>
                        <td className="px-4 py-3 font-mono text-[11px] whitespace-nowrap">
                          <div className="font-medium text-ink">
                            {rec.referenceId || '—'}
                          </div>
                          <div className="text-[10px] text-ink-muted">{rec.id}</div>
                        </td>
                        <td className="px-4 py-3 max-w-[220px]">
                          <div className="truncate font-medium text-ink" title={rec.fileName}>
                            {rec.fileName}
                          </div>
                          <div className="font-mono text-[10px] text-ink-muted tabular-nums">
                            {formatBytes(rec.fileSizeBytes)}
                            {rec.imageWidth && rec.imageHeight
                              ? ` · ${rec.imageWidth}×${rec.imageHeight}`
                              : ''}
                          </div>
                        </td>
                        <td className="px-4 py-3 text-ink-secondary">
                          <div>{formatTriageReason(rec.response.reason)}</div>
                          <div className="mt-0.5 font-mono text-[10px] text-ink-muted">
                            {rec.inferenceSource === 'mock-simulation'
                              ? 'Demo Simulation'
                              : 'Live Backend'}
                          </div>
                        </td>
                        <td className="px-4 py-3 font-mono text-[11px] text-ink-secondary whitespace-nowrap tabular-nums">
                          {formatTimestamp(rec.timestampIso)}
                        </td>
                        <td className="px-4 py-3 text-right whitespace-nowrap">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => onOpenRecord(rec)}
                              className="inline-flex items-center gap-1 rounded border border-border-strong bg-surface px-2.5 py-1 text-xs font-medium text-ink hover:bg-surface-subtle"
                            >
                              <ExternalLink className="h-3 w-3" aria-hidden="true" />
                              <span>Open</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteRecord(rec.id)}
                              aria-label={`Delete record ${rec.id}`}
                              className="rounded border border-border p-1 text-ink-muted hover:border-triage-red-border hover:bg-triage-red-bg hover:text-triage-red-ink"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
