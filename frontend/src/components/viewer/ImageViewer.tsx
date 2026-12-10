import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Maximize2,
  Replace,
  RotateCcw,
  RotateCw,
  Trash2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useRef } from 'react';
import { formatBytes, isSyntheticPlaceholderFile } from '../../utils/fileValidation';

interface ImageViewerProps {
  file: File;
  previewUrl: string;
  dimensions: { width: number; height: number } | null;
  previewError: boolean;
  onImageLoad: (dims: { width: number; height: number }) => void;
  onImageError: () => void;
  onReplaceFile: (file: File) => void;
  onClearFile: () => void;
  disabled?: boolean;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 3.0;
const ZOOM_STEP = 0.25;

export function ImageViewer({
  file,
  previewUrl,
  dimensions,
  previewError,
  onImageLoad,
  onImageError,
  onReplaceFile,
  onClearFile,
  disabled = false,
}: ImageViewerProps) {
  const replaceInputRef = useRef<HTMLInputElement | null>(null);

  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);

  const isPlaceholder = isSyntheticPlaceholderFile(file);

  useEffect(() => {
    setZoom(1);
    setRotation(0);
  }, [previewUrl]);

  const rotationLabel = useMemo(() => {
    const norm = ((rotation % 360) + 360) % 360;
    return `${norm}°`;
  }, [rotation]);

  const handleZoomIn = () =>
    setZoom((z) => Math.min(MAX_ZOOM, Number((z + ZOOM_STEP).toFixed(2))));
  const handleZoomOut = () =>
    setZoom((z) => Math.max(MIN_ZOOM, Number((z - ZOOM_STEP).toFixed(2))));
  const handleFit = () => {
    setZoom(1);
    setRotation(0);
  };
  const handleRotateLeft = () => setRotation((r) => r - 90);
  const handleRotateRight = () => setRotation((r) => r + 90);

  return (
    <div className="rounded-md border border-border bg-surface overflow-hidden">
      {/* Matte Dark Clinical Viewing Stage */}
      <div className="bg-stage text-white">
        {/* Stage Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-stage-border bg-stage-surface px-3 py-2">
          <div
            className="flex flex-wrap items-center gap-1"
            role="toolbar"
            aria-label="Image viewer controls"
          >
            <button
              type="button"
              onClick={handleZoomOut}
              disabled={previewError || zoom <= MIN_ZOOM}
              aria-label="Zoom out"
              title="Zoom out"
              className="rounded p-1.5 text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-40"
            >
              <ZoomOut className="h-4 w-4" />
            </button>
            <span
              className="min-w-[46px] text-center font-mono text-xs text-zinc-200 tabular-nums"
              data-testid="viewer-zoom-readout"
            >
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={handleZoomIn}
              disabled={previewError || zoom >= MAX_ZOOM}
              aria-label="Zoom in"
              title="Zoom in"
              className="rounded p-1.5 text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-40"
            >
              <ZoomIn className="h-4 w-4" />
            </button>

            <span className="mx-1 h-4 w-px bg-stage-border" aria-hidden="true" />

            <button
              type="button"
              onClick={handleRotateLeft}
              disabled={previewError}
              aria-label="Rotate 90 degrees counter-clockwise"
              title="Rotate 90° left (preview only)"
              className="rounded p-1.5 text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-40"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleRotateRight}
              disabled={previewError}
              aria-label="Rotate 90 degrees clockwise"
              title="Rotate 90° right (preview only)"
              className="rounded p-1.5 text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-40"
            >
              <RotateCw className="h-4 w-4" />
            </button>
            <span
              className="ml-0.5 font-mono text-[11px] text-zinc-400 tabular-nums"
              data-testid="viewer-rotation-readout"
            >
              {rotationLabel}
            </span>

            <span className="mx-1 h-4 w-px bg-stage-border" aria-hidden="true" />

            <button
              type="button"
              onClick={handleFit}
              disabled={previewError}
              className="inline-flex items-center gap-1 rounded px-2 py-1 font-mono text-[11px] text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-40"
            >
              <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>

          <span className="font-mono text-[11px] text-zinc-400">
            {isPlaceholder ? 'Illustrative Placeholder' : 'Uploaded Photograph (Unmodified)'}
          </span>
        </div>

        {/* Viewport Stage */}
        <div className="relative flex min-h-[340px] sm:min-h-[420px] items-center justify-center overflow-auto p-4">
          {previewError ? (
            <div className="max-w-md rounded border border-stage-border bg-stage-surface p-5 text-center">
              <AlertTriangle className="mx-auto h-7 w-7 text-amber-400" aria-hidden="true" />
              <h3 className="mt-2.5 text-sm font-semibold text-zinc-100">
                Browser preview unavailable
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">
                This browser cannot render a visual preview for{' '}
                <code className="text-zinc-100">{file.name}</code> (common with TIFF files or
                corrupted payloads). Your original file bytes remain intact, or you can replace the
                file.
              </p>
            </div>
          ) : (
            <div
              className="relative inline-flex items-center justify-center transition-transform duration-150 ease-out"
              style={{
                transform: `scale(${zoom}) rotate(${rotation}deg)`,
                transformOrigin: 'center center',
              }}
            >
              {previewUrl && (
                <img
                  src={previewUrl}
                  alt={
                    isPlaceholder
                      ? `Illustrative demo placeholder: ${file.name}`
                      : `Uploaded oral photograph preview: ${file.name}`
                  }
                  onLoad={(e) => {
                    const img = e.currentTarget;
                    onImageLoad({ width: img.naturalWidth, height: img.naturalHeight });
                  }}
                  onError={onImageError}
                  className="max-h-[400px] max-w-full rounded-sm object-contain select-none"
                />
              )}
            </div>
          )}
        </div>
      </div>

      {/* File Metadata & Replace/Clear Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border bg-surface px-4 py-3 text-xs">
        <div className="min-w-0 space-y-0.5">
          <p className="truncate font-medium text-ink" title={file.name}>
            {file.name}
          </p>
          <p className="font-mono text-[11px] text-ink-muted tabular-nums">
            {dimensions ? `${dimensions.width} × ${dimensions.height} px` : 'Dimensions unavailable'} ·{' '}
            {formatBytes(file.size)} · {file.type || 'unknown MIME'}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={replaceInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.webp,.bmp,.avif,.tif,.tiff"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onReplaceFile(f);
              e.target.value = '';
            }}
            className="sr-only"
            aria-label="Replace image file"
          />
          <button
            type="button"
            disabled={disabled}
            onClick={() => replaceInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-2.5 py-1.5 text-xs font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink disabled:opacity-50"
          >
            <Replace className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Replace</span>
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={onClearFile}
            className="inline-flex items-center gap-1.5 rounded border border-border-strong bg-surface px-2.5 py-1.5 text-xs font-medium text-ink-secondary hover:border-triage-red-border hover:bg-triage-red-bg hover:text-triage-red-ink disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Clear</span>
          </button>
        </div>
      </div>
    </div>
  );
}
