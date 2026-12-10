import type {
  HealthApiResponse,
  OralTriageApiResponse,
} from '../types/triage';
import type {
  AssessmentSubmitOptions,
  AssessmentSubmitResult,
  TriageService,
} from './triageService';

/**
 * Future FastAPI integration adapter (not active in this frontend-only phase).
 * Matches the contract documented in BACKEND_INTEGRATION.md:
 *   - GET /health
 *   - POST /v1/oral-triage (multipart/form-data with raw original File under "photo")
 */
export class FastApiTriageService implements TriageService {
  private readonly baseUrl: string;

  constructor(baseUrl = '') {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  async getHealth(): Promise<HealthApiResponse> {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) {
      throw new Error(`Health check failed with HTTP ${res.status}`);
    }
    return (await res.json()) as HealthApiResponse;
  }

  async submitAssessment(
    file: File,
    options: AssessmentSubmitOptions = {}
  ): Promise<AssessmentSubmitResult> {
    const { signal, onStageChange } = options;
    onStageChange?.(0);

    const formData = new FormData();
    // Send untouched original File so backend load_rgb() preserves EXIF orientation
    formData.append('photo', file, file.name);

    const startedAt = performance.now();
    const res = await fetch(`${this.baseUrl}/v1/oral-triage`, {
      method: 'POST',
      body: formData,
      signal,
    });

    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      throw new Error(`Inference request failed (${res.status}): ${detail || res.statusText}`);
    }

    const response = (await res.json()) as OralTriageApiResponse;
    return {
      response,
      modelVersion: 'fastapi-live',
      inferenceSource: 'fastapi-backend',
      simulatedDurationMs: Math.round(performance.now() - startedAt),
      scenarioId: 'amber_uncertain',
    };
  }
}
