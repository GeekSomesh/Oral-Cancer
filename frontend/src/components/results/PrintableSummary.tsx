import type { AssessmentRecord } from '../../types/triage';
import { formatBytes, formatTimestamp } from '../../utils/fileValidation';
import { formatTriageReason } from '../shared/TriageBadge';

interface PrintableSummaryProps {
  record: AssessmentRecord | null;
}

/**
 * Print-only Research Triage Summary rendered cleanly on A4/Letter via @media print.
 * Strictly labelled as a Research Triage Summary — never a diagnostic report.
 */
export function PrintableSummary({ record }: PrintableSummaryProps) {
  if (!record) return null;
  const { response } = record;

  return (
    <div className="print-only text-black">
      <div className="border-b-2 border-black pb-3 mb-4">
        <div className="flex items-baseline justify-between">
          <h1 className="font-serif text-xl font-semibold">
            OralTriage — Research Triage Summary
          </h1>
          <span className="font-mono text-xs uppercase">
            {record.inferenceSource === 'mock-simulation'
              ? 'DEMO / MOCK SIMULATION'
              : 'LIVE RESEARCH INFERENCE'}
          </span>
        </div>
        <p className="mt-1 text-xs font-semibold uppercase tracking-wide">
          Research Prototype Output — Not a Diagnostic Report or Medical Certificate
        </p>
      </div>

      {/* Metadata Table */}
      <div className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-xs mb-4 border border-gray-400 p-3 print-avoid-break">
        <div>
          <span className="font-semibold">Assessment ID:</span>{' '}
          <span className="font-mono">{record.id}</span>
        </div>
        <div>
          <span className="font-semibold">Timestamp:</span>{' '}
          <span className="font-mono">{formatTimestamp(record.timestampIso)}</span>
        </div>
        <div>
          <span className="font-semibold">Reference ID:</span>{' '}
          <span className="font-mono">{record.referenceId || 'Not supplied'}</span>
        </div>
        <div>
          <span className="font-semibold">File:</span>{' '}
          <span className="font-mono">
            {record.fileName} ({formatBytes(record.fileSizeBytes)})
          </span>
        </div>
        <div>
          <span className="font-semibold">Image Dimensions:</span>{' '}
          <span className="font-mono">
            {record.imageWidth && record.imageHeight
              ? `${record.imageWidth} × ${record.imageHeight} px`
              : 'Unavailable'}
          </span>
        </div>
        <div>
          <span className="font-semibold">Model Config:</span>{' '}
          <span className="font-mono">{record.modelVersion}</span>
        </div>
      </div>

      {/* Primary Triage Summary */}
      <div className="border-2 border-black p-3.5 mb-4 print-avoid-break">
        <div className="flex items-center justify-between">
          <span className="font-mono text-base font-bold">
            INDICATOR: {response.indicator}
          </span>
          <span className="font-mono text-xs">
            Reason: {formatTriageReason(response.reason)}
          </span>
        </div>
        <p className="mt-1.5 text-xs uppercase tracking-wide text-gray-700">
          {response.research_meaning}
        </p>
        <p className="mt-1 text-sm font-semibold">
          Required Response: {response.required_response}
        </p>
        {response.indicator === 'GREEN' && (
          <p className="mt-2 text-xs font-semibold border-t border-gray-300 pt-2">
            Explicit Limitation: GREEN does not establish that the mouth is healthy or that oral
            cancer or OPMD conditions are absent.
          </p>
        )}
      </div>

      {/* Image Issues */}
      {response.image_issues.length > 0 && (
        <div className="mb-4 print-avoid-break">
          <h2 className="text-xs font-bold uppercase tracking-wider mb-1">
            Detected Image Issues
          </h2>
          <ul className="list-disc pl-5 text-xs space-y-1">
            {response.image_issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Guidance */}
      <div className="mb-4 print-avoid-break">
        <h2 className="text-xs font-bold uppercase tracking-wider mb-1">
          Recommended Guidance
        </h2>
        <ul className="list-disc pl-5 text-xs space-y-1">
          {response.guidance.map((g) => (
            <li key={g}>{g}</li>
          ))}
        </ul>
      </div>

      {/* Technical Summary */}
      <div className="mb-4 border border-gray-400 p-3 text-xs print-avoid-break">
        <h2 className="font-bold uppercase tracking-wider mb-2">
          Technical Details (Research Reference Only)
        </h2>
        <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
          <div>
            Internal malignant_like_score:{' '}
            {response.malignant_like_score !== null
              ? response.malignant_like_score.toFixed(4)
              : 'null'}
          </div>
          <div>score_reliable: {String(response.score_reliable)}</div>
          <div>
            member_score_range:{' '}
            {response.member_score_range
              ? `[${response.member_score_range[0].toFixed(4)}, ${response.member_score_range[1].toFixed(4)}]`
              : 'null'}
          </div>
          <div>
            oral_image_similarity:{' '}
            {response.oral_image_similarity !== null
              ? response.oral_image_similarity.toFixed(4)
              : 'null'}
          </div>
          <div>
            Thresholds: GREEN &lt; {response.thresholds.green_below.toFixed(4)} | RED &gt;={' '}
            {response.thresholds.red_at_or_above.toFixed(4)}
          </div>
          <div>
            Quality summary:{' '}
            {response.quality
              ? `brightness ${response.quality.brightness.toFixed(1)}, sharpness ${response.quality.sharpness.toFixed(1)}`
              : 'null (unreadable)'}
          </div>
        </div>
        <p className="mt-2 text-[11px] text-gray-700">
          Note: malignant_like_score is calibrated to the development dataset mix (~24% cancer
          prevalence), not an individual&apos;s personal cancer probability.
        </p>
      </div>

      {/* Limitations & Disclaimer */}
      <div className="border-t border-gray-400 pt-3 text-[11px] leading-relaxed text-gray-800 print-avoid-break">
        <p className="font-bold uppercase tracking-wider mb-1">Limitations &amp; Disclaimer</p>
        <p>{response.disclaimer}</p>
      </div>
    </div>
  );
}
