import { useState } from 'react';
import { ChevronDown, ChevronUp, Info } from 'lucide-react';
import { MODEL_CONFIG_SUMMARY } from '../../data/modelSpecs';
import type { AssessmentRecord, QualityMetrics } from '../../types/triage';
import { formatTimestamp } from '../../utils/fileValidation';

interface TechnicalDetailsProps {
  record: AssessmentRecord;
}

interface QualityRow {
  label: string;
  value: string;
  rule: string;
  passed: boolean;
}

function buildQualityRows(q: QualityMetrics): QualityRow[] {
  const th = MODEL_CONFIG_SUMMARY.qualityThresholds;
  return [
    {
      label: 'Dimensions (W × H)',
      value: `${q.width} × ${q.height} px`,
      rule: 'Decoded <= 1024 px long side',
      passed: true,
    },
    {
      label: 'Shorter side',
      value: `${q.min_side} px`,
      rule: `>= ${th.min_side_px} px`,
      passed: q.min_side >= th.min_side_px,
    },
    {
      label: 'Brightness (mean gray)',
      value: q.brightness.toFixed(1),
      rule: `${th.min_brightness} – ${th.max_brightness} (0–255)`,
      passed: q.brightness >= th.min_brightness && q.brightness <= th.max_brightness,
    },
    {
      label: 'Dark pixel fraction',
      value: `${(q.dark_frac * 100).toFixed(1)}%`,
      rule: `<= ${(th.max_dark_frac * 100).toFixed(0)}% (gray < 20)`,
      passed: q.dark_frac <= th.max_dark_frac,
    },
    {
      label: 'Bright pixel fraction',
      value: `${(q.bright_frac * 100).toFixed(1)}%`,
      rule: `<= ${(th.max_bright_frac * 100).toFixed(0)}% (gray > 245)`,
      passed: q.bright_frac <= th.max_bright_frac,
    },
    {
      label: 'Contrast (gray std dev)',
      value: q.contrast.toFixed(1),
      rule: `>= ${th.min_contrast}`,
      passed: q.contrast >= th.min_contrast,
    },
    {
      label: 'Sharpness (Laplacian var)',
      value: q.sharpness.toFixed(1),
      rule: `>= ${th.min_sharpness}`,
      passed: q.sharpness >= th.min_sharpness,
    },
    {
      label: 'Colourfulness (Hasler–Süsstrunk)',
      value: q.colorfulness.toFixed(1),
      rule: `>= ${th.min_colorfulness}`,
      passed: q.colorfulness >= th.min_colorfulness,
    },
    {
      label: 'Mean HSV saturation',
      value: q.saturation.toFixed(1),
      rule: 'Descriptive (0–255)',
      passed: true,
    },
    {
      label: 'Reddish mucosa fraction',
      value: `${(q.red_frac * 100).toFixed(1)}%`,
      rule: 'Descriptive HSV share',
      passed: true,
    },
  ];
}

export function TechnicalDetails({ record }: TechnicalDetailsProps) {
  const [expanded, setExpanded] = useState(false);
  const { response } = record;
  const oodMin = MODEL_CONFIG_SUMMARY.oodMinSimilarity;

  const scorePct =
    response.malignant_like_score !== null
      ? Math.max(0, Math.min(100, response.malignant_like_score * 100))
      : null;

  return (
    <div className="rounded-md border border-border bg-surface">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-sm font-medium text-ink hover:bg-canvas/60 transition-colors"
      >
        <span className="whitespace-nowrap">Technical Assessment Details</span>
        <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-ink-muted whitespace-nowrap">
          <span className="hidden sm:inline">
            {expanded ? 'Hide' : 'Inspect model & quality metrics'}
          </span>
          <span className="sm:hidden">{expanded ? 'Hide' : 'Show'}</span>
          {expanded ? (
            <ChevronUp className="h-4 w-4 shrink-0" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-4 w-4 shrink-0" aria-hidden="true" />
          )}
        </span>
      </button>

      {expanded && (
        <div className="border-t border-border px-4 py-4 space-y-5 text-xs">
          {/* Provenance & Metadata */}
          <dl className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <div className="rounded border border-border bg-canvas/50 px-3 py-2">
              <dt className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                Assessment Mode
              </dt>
              <dd className="mt-0.5 font-medium text-ink">
                {record.inferenceSource === 'mock-simulation'
                  ? 'Simulated Prototype Fixture (No Live Inference)'
                  : 'Live Research Inference'}
              </dd>
            </div>
            <div className="rounded border border-border bg-canvas/50 px-3 py-2">
              <dt className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                Model Configuration
              </dt>
              <dd className="mt-0.5 font-mono text-[11px] text-ink">{record.modelVersion}</dd>
            </div>
            <div className="rounded border border-border bg-canvas/50 px-3 py-2">
              <dt className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                Timestamp
              </dt>
              <dd className="mt-0.5 font-mono text-[11px] text-ink tabular-nums">
                {formatTimestamp(record.timestampIso)}
              </dd>
            </div>
            <div className="rounded border border-border bg-canvas/50 px-3 py-2">
              <dt className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                Duration
              </dt>
              <dd className="mt-0.5 font-mono text-[11px] text-ink tabular-nums">
                {typeof record.simulatedDurationMs === 'number'
                  ? `${(record.simulatedDurationMs / 1000).toFixed(2)} s (simulated)`
                  : '—'}
              </dd>
            </div>
          </dl>

          {record.inferenceSource === 'mock-simulation' && (
            <p className="rounded border border-border bg-canvas/50 px-3 py-2 text-[11px] leading-relaxed text-ink-secondary">
              <strong>Grad-CAM attention maps:</strong> Unavailable in simulated mode. In the live
              Python pipeline, Grad-CAM inspects 1 of 15 networks and is not lesion segmentation or
              anatomical localisation.
            </p>
          )}

          {/* Ensemble Score & Cut-offs */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-semibold text-ink">
                Internal Calibrated Model Score &amp; Triage Cut-offs
              </h3>
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[11px] ${
                  response.score_reliable
                    ? 'border-border-strong bg-surface-subtle text-ink'
                    : 'border-triage-amber-border bg-triage-amber-bg text-triage-amber-ink'
                }`}
              >
                {response.score_reliable ? 'score_reliable: true' : 'score_reliable: false (suppressed)'}
              </span>
            </div>

            <div className="rounded border border-border bg-canvas/50 p-3 space-y-2.5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                    malignant_like_score
                  </div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-ink tabular-nums">
                    {response.malignant_like_score !== null
                      ? response.malignant_like_score.toFixed(4)
                      : '— (null)'}
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                    15-Member Score Range
                  </div>
                  <div className="mt-0.5 font-mono text-sm text-ink tabular-nums">
                    {response.member_score_range
                      ? `${response.member_score_range[0].toFixed(4)} – ${response.member_score_range[1].toFixed(4)}`
                      : '— (null)'}
                  </div>
                </div>
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                    Oral-Image Similarity (5-NN)
                  </div>
                  <div className="mt-0.5 font-mono text-sm text-ink tabular-nums">
                    {response.oral_image_similarity !== null ? (
                      <>
                        {response.oral_image_similarity.toFixed(4)}{' '}
                        <span className="text-[11px] text-ink-muted">
                          (min {oodMin.toFixed(4)})
                        </span>
                      </>
                    ) : (
                      '— (null)'
                    )}
                  </div>
                </div>
              </div>

              {/* Threshold Scale Bar */}
              <div>
                <div className="relative h-3 w-full overflow-hidden rounded-sm border border-border bg-surface">
                  <div
                    className="absolute inset-y-0 left-0 bg-triage-green-bg border-r border-triage-green-border"
                    style={{ width: `${response.thresholds.green_below * 100}%` }}
                  />
                  <div
                    className="absolute inset-y-0 bg-triage-amber-bg border-r border-triage-amber-border"
                    style={{
                      left: `${response.thresholds.green_below * 100}%`,
                      width: `${(response.thresholds.red_at_or_above - response.thresholds.green_below) * 100}%`,
                    }}
                  />
                  <div
                    className="absolute inset-y-0 right-0 bg-triage-red-bg"
                    style={{
                      left: `${response.thresholds.red_at_or_above * 100}%`,
                    }}
                  />
                  {scorePct !== null && (
                    <div
                      className={`absolute top-0 bottom-0 w-1 ${
                        response.score_reliable ? 'bg-ink' : 'bg-ink-muted/60'
                      }`}
                      style={{ left: `calc(${scorePct}% - 2px)` }}
                      title={`Score ${response.malignant_like_score?.toFixed(4)}`}
                    />
                  )}
                </div>
                <div className="mt-1 flex justify-between font-mono text-[10px] text-ink-muted tabular-nums">
                  <span>0.000</span>
                  <span>GREEN &lt; {response.thresholds.green_below.toFixed(4)}</span>
                  <span>RED &gt;= {response.thresholds.red_at_or_above.toFixed(4)}</span>
                  <span>1.000</span>
                </div>
              </div>

              <p className="flex items-start gap-1.5 text-[11px] leading-relaxed text-ink-secondary">
                <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" />
                <span>
                  Internal Platt-calibrated research score (fitted on a ~24% cancer development mix).
                  It is <strong>not</strong> an individual&apos;s cancer probability.
                  {!response.score_reliable &&
                    ' Marked unreliable because the image failed the quality or oral-photo check.'}
                </span>
              </p>
            </div>
          </div>

          {/* Quality Metrics Table */}
          <div className="space-y-2">
            <h3 className="font-semibold text-ink">Image Quality Measurements</h3>
            {response.quality === null ? (
              <p className="rounded border border-border bg-canvas/50 px-3 py-2.5 text-ink-secondary">
                Quality metrics unavailable (<code className="font-mono">null</code>) because the
                image file could not be decoded.
              </p>
            ) : (
              <div className="overflow-x-auto rounded border border-border">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-border bg-canvas/80 font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                      <th className="px-3 py-2 font-medium">Metric</th>
                      <th className="px-3 py-2 font-medium">Measured</th>
                      <th className="px-3 py-2 font-medium">Gate Rule</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {buildQualityRows(response.quality).map((row) => (
                      <tr key={row.label} className="bg-surface">
                        <td className="px-3 py-1.5 font-medium text-ink">{row.label}</td>
                        <td className="px-3 py-1.5 font-mono text-ink tabular-nums">{row.value}</td>
                        <td className="px-3 py-1.5 font-mono text-[11px] text-ink-muted">
                          {row.rule}
                        </td>
                        <td className="px-3 py-1.5 font-mono text-[11px]">
                          {row.passed ? (
                            <span className="text-triage-green-ink">Pass</span>
                          ) : (
                            <span className="font-semibold text-triage-amber-ink">Flagged</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
