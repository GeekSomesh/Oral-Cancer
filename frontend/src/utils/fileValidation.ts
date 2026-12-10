import { ACCEPTED_EXTENSIONS, MAX_UPLOAD_BYTES } from '../data/modelSpecs';

export interface FileValidationResult {
  valid: boolean;
  error?: string;
  isHeic?: boolean;
  extension: string;
}

export function getFileExtension(fileName: string): string {
  const dot = fileName.lastIndexOf('.');
  return dot >= 0 ? fileName.slice(dot).toLowerCase() : '';
}

export function validateUploadFile(file: File): FileValidationResult {
  const ext = getFileExtension(file.name);

  if (ext === '.heic' || ext === '.heif' || file.type === 'image/heic' || file.type === 'image/heif') {
    return {
      valid: false,
      isHeic: true,
      extension: ext || '.heic',
      error:
        'HEIC / HEIF images (common on iPhone) are not currently supported by the backend decoder. Please export or convert the photo to JPEG or PNG without cropping.',
    };
  }

  const hasAcceptedExt = (ACCEPTED_EXTENSIONS as readonly string[]).includes(ext);
  const hasAcceptedMime = file.type.startsWith('image/') && file.type !== 'image/svg+xml';

  if (!hasAcceptedExt && !hasAcceptedMime) {
    return {
      valid: false,
      extension: ext,
      error: `Unsupported file format${ext ? ` (${ext})` : ''}. Accepted formats: JPG/JPEG, PNG, WEBP, BMP, AVIF, TIF/TIFF.`,
    };
  }

  if (ext === '.svg' || file.type === 'image/svg+xml') {
    return {
      valid: false,
      extension: '.svg',
      error: 'Vector graphics (SVG) are not supported. Upload a raster photograph (JPG, PNG, WEBP, AVIF, BMP, or TIFF).',
    };
  }

  if (file.size === 0) {
    return {
      valid: false,
      extension: ext,
      error: 'The selected file is empty (0 bytes) and cannot be assessed.',
    };
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return {
      valid: false,
      extension: ext,
      error: `File exceeds the ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB upload limit (${formatBytes(file.size)}).`,
    };
  }

  return { valid: true, extension: ext };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatTimestamp(iso: string): string {
  try {
    return new Intl.DateTimeFormat(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}

export function generateAssessmentId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `TRG-${crypto.randomUUID().slice(0, 8).toUpperCase()}`;
  }
  return `TRG-${Math.random().toString(36).slice(2, 10).toUpperCase()}`;
}

export const SYNTHETIC_PLACEHOLDER_PREFIX = 'demo-illustrative-placeholder';

export function isSyntheticPlaceholderFile(file: File): boolean {
  return file.name.startsWith(SYNTHETIC_PLACEHOLDER_PREFIX);
}

/**
 * Generates an explicitly labelled, non-clinical illustrative placeholder card
 * for testing the viewer and simulated fixture flow without a real oral photo.
 */
export async function createSyntheticSampleFile(
  kind: 'oral_placeholder' | 'low_res_placeholder' = 'oral_placeholder'
): Promise<File> {
  const width = kind === 'low_res_placeholder' ? 96 : 800;
  const height = kind === 'low_res_placeholder' ? 96 : 640;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');

  if (ctx) {
    // Neutral matte slate-charcoal technical calibration frame (never mimics oral mucosa)
    ctx.fillStyle = '#1b1f26';
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = '#2d3440';
    ctx.lineWidth = Math.max(1, width / 800);
    const step = Math.max(16, Math.round(width / 10));
    for (let x = step; x < width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = step; y < height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Center framing crosshair
    ctx.strokeStyle = '#3d8b99';
    ctx.lineWidth = Math.max(1, width / 400);
    ctx.strokeRect(width * 0.14, height * 0.18, width * 0.72, height * 0.64);

    if (width >= 200) {
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 18px "IBM Plex Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('ILLUSTRATIVE DEMO PLACEHOLDER', width * 0.5, height * 0.45);

      ctx.fillStyle = '#94a3b8';
      ctx.font = '13px "IBM Plex Mono", monospace';
      ctx.fillText('NOT AN ORAL-CAVITY PHOTOGRAPH', width * 0.5, height * 0.52);
      ctx.fillText(`CALIBRATION FRAME · ${width} × ${height} PX`, width * 0.5, height * 0.58);
    }
  }

  const blob = await new Promise<Blob>((resolve) => {
    canvas.toBlob((b) => resolve(b ?? new Blob(['demo'], { type: 'image/png' })), 'image/png');
  });

  const name =
    kind === 'low_res_placeholder'
      ? `${SYNTHETIC_PLACEHOLDER_PREFIX}-lowres.png`
      : `${SYNTHETIC_PLACEHOLDER_PREFIX}.png`;

  return new File([blob], name, { type: 'image/png' });
}
