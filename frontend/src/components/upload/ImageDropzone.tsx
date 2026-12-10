import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { AlertCircle, Camera, FileImage, Info, Upload } from 'lucide-react';
import { ACCEPTED_EXTENSIONS } from '../../data/modelSpecs';
import { createSyntheticSampleFile, validateUploadFile } from '../../utils/fileValidation';

interface ImageDropzoneProps {
  onFileAccepted: (file: File) => void;
  validationError: string | null;
  onValidationError: (msg: string | null) => void;
}

export function ImageDropzone({
  onFileAccepted,
  validationError,
  onValidationError,
}: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);

  const processFile = (file: File | undefined) => {
    if (!file) return;
    const result = validateUploadFile(file);
    if (!result.valid) {
      onValidationError(result.error ?? 'Selected file is not valid.');
      return;
    }
    onValidationError(null);
    onFileAccepted(file);
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    processFile(file);
    e.target.value = '';
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    processFile(file);
  };

  const handleLoadSample = async () => {
    setLoadingSample(true);
    onValidationError(null);
    try {
      const sample = await createSyntheticSampleFile('oral_placeholder');
      onFileAccepted(sample);
    } finally {
      setLoadingSample(false);
    }
  };

  return (
    <div className="rounded-md border border-border bg-surface p-5 sm:p-6">
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`flex flex-col items-center justify-center rounded border border-dashed px-6 py-10 text-center transition-colors ${
          isDragging
            ? 'border-accent bg-accent-soft/60'
            : 'border-border-strong bg-canvas/50 hover:border-accent/60'
        }`}
      >
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded border border-border bg-surface text-accent">
          <Upload className="h-5 w-5" aria-hidden="true" />
        </div>

        <h2 className="text-base font-semibold text-ink">
          Select an oral cavity photograph
        </h2>
        <p className="mt-1 max-w-md text-sm text-ink-secondary">
          Drag and drop an image file here, or browse from your device. The original file is
          preserved without resizing or re-encoding.
        </p>

        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS.join(',')}
          onChange={handleInputChange}
          className="sr-only"
          aria-label="Select oral cavity photograph"
          data-testid="file-input"
        />

        <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-accent-hover transition-colors"
          >
            <FileImage className="h-4 w-4" aria-hidden="true" />
            Choose Image File
          </button>

          <button
            type="button"
            onClick={handleLoadSample}
            disabled={loadingSample}
            className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-3.5 py-2 text-sm font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink transition-colors disabled:opacity-60"
          >
            <Camera className="h-4 w-4" aria-hidden="true" />
            {loadingSample ? 'Loading placeholder…' : 'Load Illustrative Placeholder'}
          </button>
        </div>

        <p className="mt-4 font-mono text-[11px] text-ink-muted">
          Supported: JPG / JPEG, PNG, WEBP, BMP, AVIF, TIF / TIFF · Max 25 MB · 1 image per assessment
        </p>
      </div>

      {validationError && (
        <div
          role="alert"
          className="mt-4 flex items-start gap-2.5 rounded border border-triage-red-border bg-triage-red-bg px-3.5 py-3 text-sm text-triage-red-ink"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-triage-red" aria-hidden="true" />
          <div>
            <p className="font-medium">File not accepted</p>
            <p className="mt-0.5 text-xs leading-relaxed">{validationError}</p>
          </div>
        </div>
      )}

      {/* Practical Format & Capture Guidance */}
      <div className="mt-5 grid gap-3 sm:grid-cols-2">
        <div className="rounded border border-border bg-canvas/60 px-3.5 py-3 text-xs text-ink-secondary">
          <div className="flex items-center gap-1.5 font-medium text-ink">
            <Info className="h-3.5 w-3.5 text-accent" aria-hidden="true" />
            <span>iPhone / HEIC format notice</span>
          </div>
          <p className="mt-1 leading-relaxed">
            <strong>HEIC / HEIF</strong> photos are not currently supported by the backend decoder.
            Export or convert to <strong>JPEG or PNG</strong> without cropping before uploading.
          </p>
        </div>

        <div className="rounded border border-border bg-canvas/60 px-3.5 py-3 text-xs text-ink-secondary">
          <div className="font-medium text-ink">Capture guidelines (quality gate)</div>
          <ul className="mt-1 space-y-0.5 list-disc pl-4 leading-relaxed">
            <li>Even daylight or torch lighting into the mouth (avoid harsh flash glare)</li>
            <li>Tap to focus clearly on the area of concern; short side &ge; 128 px</li>
            <li>Standard colour RGB photograph showing oral mucosa, lips, or tongue</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
