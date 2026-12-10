/**
 * TypeScript contracts mirroring the exact Python OralCancerTriage.predict()
 * and OralCancerTriage.unreadable_result() schemas in src/triage.py.
 */

export type TriageIndicator = 'RED' | 'AMBER' | 'GREEN';

export type TriageReason =
  | 'high_model_score'
  | 'uncertain_model_output'
  | 'low_model_score'
  | 'poor_image_quality'
  | 'not_an_oral_cavity_image'
  | 'unreadable_image';

export interface TriageThresholds {
  green_below: number;
  red_at_or_above: number;
}

export interface QualityMetrics {
  width: number;
  height: number;
  min_side: number;
  brightness: number;
  contrast: number;
  dark_frac: number;
  bright_frac: number;
  sharpness: number;
  colorfulness: number;
  saturation: number;
  red_frac: number;
}

/**
 * Exact JSON response returned by src/triage.py (OralCancerTriage.predict / unreadable_result)
 * and planned for POST /v1/oral-triage.
 */
export interface OralTriageApiResponse {
  indicator: TriageIndicator;
  research_meaning: string;
  required_response: string;
  reason: TriageReason;
  guidance: string[];
  image_issues: string[];
  malignant_like_score: number | null;
  score_reliable: boolean;
  member_score_range: [number, number] | null;
  thresholds: TriageThresholds;
  oral_image_similarity: number | null;
  quality: QualityMetrics | null;
  disclaimer: string;
}

export interface HealthApiResponse {
  status: 'ready' | 'warming_up' | 'error' | 'mock';
  mode: 'mock' | 'fastapi';
  device?: string;
  model_version?: string;
  thresholds?: TriageThresholds;
}

export type MockScenarioId =
  | 'red_high_score'
  | 'amber_poor_quality'
  | 'amber_not_oral'
  | 'amber_uncertain'
  | 'amber_unreadable'
  | 'green_low_score';

export interface MockScenarioMeta {
  id: MockScenarioId;
  label: string;
  shortTag: string;
  indicator: TriageIndicator;
  reason: TriageReason;
  description: string;
  sampleCaption: string;
}

export interface AssessmentRecord {
  id: string;
  referenceId?: string;
  timestampIso: string;
  fileName: string;
  fileSizeBytes: number;
  fileType: string;
  imageWidth: number | null;
  imageHeight: number | null;
  inferenceSource: 'mock-simulation' | 'fastapi-backend';
  simulatedDurationMs?: number;
  scenarioId?: MockScenarioId;
  modelVersion: string;
  response: OralTriageApiResponse;
}

export type PipelineStageId =
  | 'preparing_image'
  | 'assessing_quality'
  | 'verifying_oral_image'
  | 'running_ensemble'
  | 'applying_calibration'
  | 'preparing_summary';

export interface PipelineStage {
  id: PipelineStageId;
  label: string;
  detail: string;
}

export type AppPage = 'new-assessment' | 'history' | 'methodology' | 'settings';

export interface AppSettings {
  requirePreRunAcknowledgement: boolean;
  persistDemoHistory: boolean;
}
