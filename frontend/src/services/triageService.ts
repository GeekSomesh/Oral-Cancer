import { MOCK_FIXTURES } from '../data/mockFixtures';
import { MODEL_CONFIG_SUMMARY, PIPELINE_STAGES } from '../data/modelSpecs';
import type {
  HealthApiResponse,
  MockScenarioId,
  OralTriageApiResponse,
} from '../types/triage';

export interface AssessmentSubmitOptions {
  signal?: AbortSignal;
  scenario?: MockScenarioId;
  imageDimensions?: { width: number; height: number } | null;
  previewUnreadable?: boolean;
  stepDelayMs?: number;
  onStageChange?: (stageIndex: number) => void;
}

export interface AssessmentSubmitResult {
  response: OralTriageApiResponse;
  modelVersion: string;
  inferenceSource: 'mock-simulation' | 'fastapi-backend';
  simulatedDurationMs: number;
  scenarioId: MockScenarioId;
}

export interface TriageService {
  getHealth(): Promise<HealthApiResponse>;
  submitAssessment(
    file: File,
    options?: AssessmentSubmitOptions
  ): Promise<AssessmentSubmitResult>;
}

function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Assessment cancelled', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Assessment cancelled', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function cloneResponse(r: OralTriageApiResponse): OralTriageApiResponse {
  return {
    ...r,
    guidance: [...r.guidance],
    image_issues: [...r.image_issues],
    member_score_range: r.member_score_range ? [...r.member_score_range] : null,
    thresholds: { ...r.thresholds },
    quality: r.quality ? { ...r.quality } : null,
  };
}

/**
 * Simulated mock triage service for Phase 1 frontend development.
 * Explicitly marks all responses as simulated and mirrors src/triage.py semantics.
 */
export class MockTriageService implements TriageService {
  async getHealth(): Promise<HealthApiResponse> {
    return {
      status: 'mock',
      mode: 'mock',
      device: 'simulated-browser-mock',
      model_version: MODEL_CONFIG_SUMMARY.modelVersion,
      thresholds: { ...MODEL_CONFIG_SUMMARY.thresholds },
    };
  }

  async submitAssessment(
    file: File,
    options: AssessmentSubmitOptions = {}
  ): Promise<AssessmentSubmitResult> {
    const {
      signal,
      scenario = 'amber_uncertain',
      imageDimensions = null,
      previewUnreadable = false,
      stepDelayMs = 340,
      onStageChange,
    } = options;

    const startedAt = performance.now();

    for (let i = 0; i < PIPELINE_STAGES.length; i += 1) {
      if (signal?.aborted) {
        throw new DOMException('Assessment cancelled', 'AbortError');
      }
      onStageChange?.(i);
      await abortableSleep(stepDelayMs, signal);
    }

    const base = cloneResponse(MOCK_FIXTURES[scenario]);

    // Preserve real uploaded file dimensions in quality metrics when available and non-unreadable
    if (base.quality && imageDimensions && imageDimensions.width > 0 && imageDimensions.height > 0) {
      base.quality.width = imageDimensions.width;
      base.quality.height = imageDimensions.height;
      base.quality.min_side = Math.min(imageDimensions.width, imageDimensions.height);
    }

    // If caller didn't force unreadable and uploaded a file with 0 bytes, mirror unreadable_result
    if (file.size === 0 || (previewUnreadable && scenario === 'amber_unreadable')) {
      const unreadable = cloneResponse(MOCK_FIXTURES.amber_unreadable);
      return {
        response: unreadable,
        modelVersion: MODEL_CONFIG_SUMMARY.modelVersion,
        inferenceSource: 'mock-simulation',
        simulatedDurationMs: Math.round(performance.now() - startedAt),
        scenarioId: 'amber_unreadable',
      };
    }

    return {
      response: base,
      modelVersion: MODEL_CONFIG_SUMMARY.modelVersion,
      inferenceSource: 'mock-simulation',
      simulatedDurationMs: Math.round(performance.now() - startedAt),
      scenarioId: scenario,
    };
  }
}

export const triageService: TriageService = new MockTriageService();
