import { useEffect, useRef, useState } from 'react';
import { ArrowLeft, Info, Play, ShieldCheck } from 'lucide-react';
import { AssessmentProgress } from '../components/assessment/AssessmentProgress';
import { DemoScenarioDrawer } from '../components/assessment/DemoScenarioDrawer';
import { PrintableSummary } from '../components/results/PrintableSummary';
import { TriageResultPanel } from '../components/results/TriageResultPanel';
import { ImageDropzone } from '../components/upload/ImageDropzone';
import { ImageViewer } from '../components/viewer/ImageViewer';
import { triageService } from '../services/triageService';
import type {
  AppSettings,
  AssessmentRecord,
  MockScenarioId,
} from '../types/triage';
import {
  createSyntheticSampleFile,
  formatBytes,
  formatTimestamp,
  generateAssessmentId,
} from '../utils/fileValidation';

interface NewAssessmentPageProps {
  settings: AppSettings;
  devModeAvailable: boolean;
  devPanelOpen: boolean;
  onCloseDevPanel: () => void;
  selectedScenario: MockScenarioId;
  onSelectScenario: (id: MockScenarioId) => void;
  selectedFile: File | null;
  onSelectFile: (file: File | null) => void;
  activeRecord: AssessmentRecord | null;
  onAssessmentComplete: (record: AssessmentRecord) => void;
  onClearActiveRecord: () => void;
  onOpenMethodology: () => void;
}

type FlowPhase = 'idle' | 'ready' | 'running' | 'result';

export function NewAssessmentPage({
  settings,
  devModeAvailable,
  devPanelOpen,
  onCloseDevPanel,
  selectedScenario,
  onSelectScenario,
  selectedFile,
  onSelectFile,
  activeRecord,
  onAssessmentComplete,
  onClearActiveRecord,
  onOpenMethodology,
}: NewAssessmentPageProps) {
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [dimensions, setDimensions] = useState<{ width: number; height: number } | null>(null);
  const [previewError, setPreviewError] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const [referenceId, setReferenceId] = useState('');
  const [acknowledged, setAcknowledged] = useState(!settings.requirePreRunAcknowledgement);
  const [stageIndex, setStageIndex] = useState(0);
  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const stepDelayMs = import.meta.env.MODE === 'test' ? 0 : 240;

  useEffect(() => {
    if (!settings.requirePreRunAcknowledgement) {
      setAcknowledged(true);
    }
  }, [settings.requirePreRunAcknowledgement]);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('');
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const phase: FlowPhase = isRunning
    ? 'running'
    : activeRecord
      ? 'result'
      : selectedFile
        ? 'ready'
        : 'idle';

  const handleFileAccepted = (file: File) => {
    abortRef.current?.abort();
    setIsRunning(false);
    setRunError(null);
    setPreviewError(false);
    setDimensions(null);
    onClearActiveRecord();
    onSelectFile(file);
  };

  const handleClearFile = () => {
    abortRef.current?.abort();
    setIsRunning(false);
    setRunError(null);
    setValidationError(null);
    setPreviewError(false);
    setDimensions(null);
    onSelectFile(null);
    setReferenceId('');
    onClearActiveRecord();
  };

  const runAssessment = async (
    fileToAssess: File,
    scenarioToUse: MockScenarioId,
    dims: { width: number; height: number } | null,
    isUnreadablePreview: boolean,
    customDelayMs = stepDelayMs
  ) => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsRunning(true);
    setStageIndex(0);
    setRunError(null);

    try {
      const outcome = await triageService.submitAssessment(fileToAssess, {
        signal: controller.signal,
        scenario: scenarioToUse,
        imageDimensions: dims,
        previewUnreadable: isUnreadablePreview,
        stepDelayMs: customDelayMs,
        onStageChange: (idx) => setStageIndex(idx),
      });

      const record: AssessmentRecord = {
        id: generateAssessmentId(),
        referenceId: referenceId.trim() || undefined,
        timestampIso: new Date().toISOString(),
        fileName: fileToAssess.name,
        fileSizeBytes: fileToAssess.size,
        fileType: fileToAssess.type || 'unknown',
        imageWidth: outcome.response.quality?.width ?? dims?.width ?? null,
        imageHeight: outcome.response.quality?.height ?? dims?.height ?? null,
        inferenceSource: outcome.inferenceSource,
        simulatedDurationMs: outcome.simulatedDurationMs,
        scenarioId: outcome.scenarioId,
        modelVersion: outcome.modelVersion,
        response: outcome.response,
      };

      setIsRunning(false);
      onAssessmentComplete(record);
    } catch (err) {
      setIsRunning(false);
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setRunError(
        err instanceof Error ? err.message : 'Unable to complete simulated assessment.'
      );
    }
  };

  const handleRunClick = () => {
    if (!selectedFile) return;
    if (settings.requirePreRunAcknowledgement && !acknowledged) return;
    void runAssessment(selectedFile, selectedScenario, dimensions, previewError);
  };

  const handleCancelRun = () => {
    abortRef.current?.abort();
    setIsRunning(false);
  };

  const handleInspectScenarioFixture = async (scenarioId: MockScenarioId) => {
    onSelectScenario(scenarioId);
    let file = selectedFile;
    let dims = dimensions;
    let unreadable = previewError;

    if (!file) {
      const sampleKind =
        scenarioId === 'amber_poor_quality' ? 'low_res_placeholder' : 'oral_placeholder';
      file = await createSyntheticSampleFile(sampleKind);
      onSelectFile(file);
      setPreviewError(false);
      setValidationError(null);
      dims =
        sampleKind === 'low_res_placeholder'
          ? { width: 96, height: 96 }
          : { width: 800, height: 640 };
      setDimensions(dims);
      unreadable = false;
    }

    onClearActiveRecord();
    if (settings.requirePreRunAcknowledgement) {
      setAcknowledged(true);
    }
    await runAssessment(file, scenarioId, dims, unreadable, import.meta.env.MODE === 'test' ? 0 : 80);
  };

  const isHistoricalSummaryOnly = Boolean(activeRecord && !selectedFile);

  return (
    <>
      <div className="no-print space-y-5">
        {/* Page Header */}
        <div className="flex flex-col gap-2 border-b border-border pb-4 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <h1 className="font-serif text-2xl sm:text-[28px] font-medium tracking-tight text-ink">
              Oral Cavity Photograph Triage
            </h1>
            <p className="mt-1 text-sm text-ink-secondary">
              Image-first research workbench for evaluating oral cavity photographs under the
              RED / AMBER / GREEN triage protocol.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenMethodology}
            className="self-start sm:self-auto font-mono text-xs text-accent hover:underline"
          >
            Methodology &amp; limitations &rarr;
          </button>
        </div>

        {/* Development-only Fixture Controls (hidden in ordinary flow) */}
        {devModeAvailable && (
          <DemoScenarioDrawer
            open={devPanelOpen}
            selectedScenario={selectedScenario}
            onSelectScenario={onSelectScenario}
            onRunScenarioSample={(id) => void handleInspectScenarioFixture(id)}
            onClose={onCloseDevPanel}
          />
        )}

        {/* Empty Landing State */}
        {phase === 'idle' && (
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1.2fr)_minmax(320px,0.8fr)]">
            <ImageDropzone
              onFileAccepted={handleFileAccepted}
              validationError={validationError}
              onValidationError={setValidationError}
            />

            <aside className="rounded-md border border-border bg-surface p-5 space-y-4 self-start">
              <div>
                <span className="font-mono text-[11px] uppercase tracking-wider text-accent">
                  Prototype Scope
                </span>
                <h2 className="mt-1 text-base font-semibold text-ink">
                  What this workbench evaluates
                </h2>
              </div>

              <ol className="space-y-2.5 text-xs leading-relaxed text-ink-secondary list-decimal pl-4">
                <li>
                  <strong className="text-ink">Image quality gate:</strong> Checks resolution
                  (&ge; 128 px short side), exposure, contrast, sharpness, and colourfulness.
                </li>
                <li>
                  <strong className="text-ink">Oral-cavity verification:</strong> Compares DINOv2
                  features against 2,580 reference oral photographs.
                </li>
                <li>
                  <strong className="text-ink">15-network ensemble triage:</strong> Produces a
                  calibrated RED, AMBER, or GREEN research indicator.
                </li>
              </ol>

              <div className="rounded border border-border bg-canvas/70 p-3 text-xs leading-relaxed text-ink-secondary">
                <p className="font-semibold text-ink">Not a diagnostic device</p>
                <p className="mt-1">
                  This prototype cannot diagnose or rule out oral cancer. A{' '}
                  <span className="font-mono font-medium text-triage-green-ink">GREEN</span>{' '}
                  indicator never means healthy or cancer-free.
                </p>
              </div>
            </aside>
          </div>
        )}

        {/* Active Image + Assessment Workspace */}
        {phase !== 'idle' && (
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(380px,0.85fr)] items-start">
            {/* Left Column: Image Stage */}
            <div className="space-y-3">
              {isHistoricalSummaryOnly && activeRecord ? (
                <div className="rounded-md border border-border bg-surface p-6 space-y-4">
                  <div className="flex items-center justify-between border-b border-border pb-3">
                    <span className="font-mono text-xs uppercase tracking-wider text-ink-muted">
                      Saved History Record
                    </span>
                    <button
                      type="button"
                      onClick={handleClearFile}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-accent hover:underline"
                    >
                      <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Start New Assessment</span>
                    </button>
                  </div>
                  <div className="rounded border border-border bg-stage p-6 text-center text-zinc-200">
                    <p className="text-sm font-medium">Photograph not stored in browser history</p>
                    <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">
                      For privacy, uploaded oral photographs remain in memory only during the
                      active assessment and are never saved to localStorage.
                    </p>
                    <dl className="mt-4 grid grid-cols-2 gap-2 border-t border-stage-border pt-4 text-left font-mono text-[11px]">
                      <div>
                        <dt className="text-zinc-400">Filename</dt>
                        <dd className="truncate text-zinc-100">{activeRecord.fileName}</dd>
                      </div>
                      <div>
                        <dt className="text-zinc-400">Size / Dimensions</dt>
                        <dd className="text-zinc-100">
                          {formatBytes(activeRecord.fileSizeBytes)}
                          {activeRecord.imageWidth && activeRecord.imageHeight
                            ? ` · ${activeRecord.imageWidth}×${activeRecord.imageHeight}`
                            : ''}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-zinc-400">Assessed</dt>
                        <dd className="text-zinc-100">
                          {formatTimestamp(activeRecord.timestampIso)}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-zinc-400">Reference ID</dt>
                        <dd className="text-zinc-100">{activeRecord.referenceId || '—'}</dd>
                      </div>
                    </dl>
                  </div>
                </div>
              ) : (
                selectedFile && (
                  <ImageViewer
                    file={selectedFile}
                    previewUrl={previewUrl}
                    dimensions={dimensions}
                    previewError={previewError}
                    onImageLoad={(dims) => {
                      setDimensions(dims);
                      setPreviewError(false);
                    }}
                    onImageError={() => setPreviewError(true)}
                    onReplaceFile={handleFileAccepted}
                    onClearFile={handleClearFile}
                    disabled={isRunning}
                  />
                )
              )}

              {/* Optional non-identifying reference ID when preparing an assessment */}
              {phase === 'ready' && (
                <div className="rounded-md border border-border bg-surface px-4 py-3.5">
                  <label
                    htmlFor="reference-id-input"
                    className="block text-xs font-medium text-ink"
                  >
                    Optional Research Reference Identifier
                  </label>
                  <input
                    id="reference-id-input"
                    type="text"
                    maxLength={48}
                    value={referenceId}
                    onChange={(e) => setReferenceId(e.target.value)}
                    placeholder="e.g., CASE-042 or SESSION-A"
                    className="mt-1.5 w-full rounded border border-border-strong bg-canvas/50 px-3 py-1.5 font-mono text-xs text-ink placeholder:text-ink-muted focus:border-accent focus:bg-surface"
                  />
                  <p className="mt-1.5 text-[11px] leading-relaxed text-ink-muted">
                    User-generated label only. <strong>Do not enter</strong> patient names,
                    phone numbers, dates of birth, or any personally identifiable information.
                  </p>
                </div>
              )}
            </div>

            {/* Right Column: Pre-run / Processing / Result */}
            <div>
              {phase === 'ready' && (
                <section
                  aria-label="Assessment initiation"
                  className="rounded-md border border-border bg-surface p-5 space-y-4"
                >
                  <div className="border-b border-border pb-3">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-accent">
                      Assessment Preparation
                    </span>
                    <h2 className="mt-0.5 text-base font-semibold text-ink">
                      Pre-Assessment Confirmation
                    </h2>
                  </div>

                  <ul className="space-y-2 text-xs leading-relaxed text-ink-secondary list-disc pl-4">
                    <li>
                      This preview simulates the research triage workflow; live model inference is
                      not connected in this phase.
                    </li>
                    <li>
                      Your original <code className="font-mono">File</code> object is preserved
                      unmodified (viewer zoom/rotation affects display preview only).
                    </li>
                    <li>
                      Output is a <strong className="text-ink">research triage indicator</strong>,
                      not a medical diagnosis.
                    </li>
                  </ul>

                  {settings.requirePreRunAcknowledgement && (
                    <label className="flex items-start gap-2.5 rounded border border-border bg-surface-subtle/60 px-3 py-2.5 text-xs text-ink cursor-pointer">
                      <input
                        type="checkbox"
                        checked={acknowledged}
                        onChange={(e) => setAcknowledged(e.target.checked)}
                        className="mt-0.5 h-4 w-4 accent-accent"
                      />
                      <span className="leading-relaxed">
                        I understand this is a simulated research triage prototype and its output
                        is not a clinical diagnosis.
                      </span>
                    </label>
                  )}

                  {runError && (
                    <div
                      role="alert"
                      className="rounded border border-triage-red-border bg-triage-red-bg px-3 py-2 text-xs text-triage-red-ink"
                    >
                      {runError}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={handleRunClick}
                    disabled={settings.requirePreRunAcknowledgement && !acknowledged}
                    className="inline-flex w-full items-center justify-center gap-2 rounded bg-accent px-4 py-2.5 text-sm font-medium text-white hover:bg-accent-hover transition-colors disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <Play className="h-4 w-4" aria-hidden="true" />
                    <span>Run Research Assessment</span>
                  </button>

                  <p className="flex items-center gap-1.5 text-[11px] text-ink-muted">
                    <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden="true" />
                    <span>Your image stays in browser memory and is not uploaded or saved.</span>
                  </p>
                </section>
              )}

              {phase === 'running' && (
                <AssessmentProgress currentStageIndex={stageIndex} onCancel={handleCancelRun} />
              )}

              {phase === 'result' && activeRecord && (
                <div className="space-y-3">
                  {activeRecord.inferenceSource === 'mock-simulation' && (
                    <div className="flex items-start gap-2 rounded border border-border-strong bg-surface-subtle px-3.5 py-2.5 text-xs leading-relaxed text-ink-secondary">
                      <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                      <div>
                        <span className="font-semibold text-ink">Simulated Fixture Result:</span>{' '}
                        This result is from a predefined demonstration scenario, not computed by
                        analysing the displayed image. Live model inference is not connected.
                      </div>
                    </div>
                  )}

                  <TriageResultPanel
                    record={activeRecord}
                    onPrint={() => window.print()}
                    onResetForNew={handleClearFile}
                  />
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Print-only Research Triage Summary */}
      <PrintableSummary record={activeRecord} />
    </>
  );
}
