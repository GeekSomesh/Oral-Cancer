import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { PrintableSummary } from '../components/results/PrintableSummary';
import { TriageResultPanel } from '../components/results/TriageResultPanel';
import { MOCK_FIXTURES, MOCK_SCENARIOS } from '../data/mockFixtures';
import { REPOSITORY_DISCLAIMER, TRIAGE_TEXTS } from '../data/modelSpecs';
import type { AssessmentRecord, MockScenarioId } from '../types/triage';
import {
  createSyntheticSampleFile,
  isSyntheticPlaceholderFile,
  validateUploadFile,
} from '../utils/fileValidation';

function makeRecord(scenarioId: MockScenarioId): AssessmentRecord {
  const response = MOCK_FIXTURES[scenarioId];
  return {
    id: `TRG-${scenarioId.toUpperCase()}`,
    referenceId: 'CASE-101',
    timestampIso: '2026-12-10T10:00:00.000Z',
    fileName: `${scenarioId}.jpg`,
    fileSizeBytes: 245760,
    fileType: 'image/jpeg',
    imageWidth: response.quality?.width ?? null,
    imageHeight: response.quality?.height ?? null,
    inferenceSource: 'mock-simulation',
    simulatedDurationMs: 420,
    scenarioId,
    modelVersion: 'triage_config.json (mock-1.0)',
    response,
  };
}

describe('File validation & placeholder labelling', () => {
  it('accepts supported raster formats and rejects HEIC/HEIF with iPhone guidance', () => {
    const jpg = new File(['abc'], 'oral.jpg', { type: 'image/jpeg' });
    const tiff = new File(['abc'], 'scan.tiff', { type: 'image/tiff' });
    const heic = new File(['abc'], 'IMG_1024.HEIC', { type: 'image/heic' });
    const empty = new File([], 'empty.png', { type: 'image/png' });
    const svg = new File(['<svg/>'], 'bad.svg', { type: 'image/svg+xml' });

    expect(validateUploadFile(jpg).valid).toBe(true);
    expect(validateUploadFile(tiff).valid).toBe(true);

    const heicRes = validateUploadFile(heic);
    expect(heicRes.valid).toBe(false);
    expect(heicRes.isHeic).toBe(true);
    expect(heicRes.error).toMatch(/iPhone|HEIC/i);

    expect(validateUploadFile(empty).valid).toBe(false);
    expect(validateUploadFile(svg).valid).toBe(false);
  });

  it('creates an explicitly labelled illustrative placeholder file', async () => {
    const sample = await createSyntheticSampleFile('oral_placeholder');
    expect(isSyntheticPlaceholderFile(sample)).toBe(true);
  });
});

describe('Mock fixtures & TriageResultPanel invariants', () => {
  it('renders all 6 mock scenarios with mandatory response, disclaimer, and distinct AMBER explanations', async () => {
    const user = userEvent.setup();

    for (const sc of MOCK_SCENARIOS) {
      const rec = makeRecord(sc.id);
      const { unmount } = render(
        <TriageResultPanel
          record={rec}
          onPrint={vi.fn()}
          onResetForNew={vi.fn()}
        />
      );

      expect(
        screen.getByText(TRIAGE_TEXTS[rec.response.indicator].required_response)
      ).toBeInTheDocument();
      expect(screen.getByText(REPOSITORY_DISCLAIMER)).toBeInTheDocument();

      await user.click(screen.getByRole('button', { name: /Technical Assessment Details/i }));
      if (sc.id === 'amber_unreadable') {
        expect(screen.getAllByText(/— \(null\)/)).toHaveLength(3);
        expect(screen.getByText(/Quality metrics unavailable/i)).toBeInTheDocument();
      } else {
        expect(screen.getByText(/Image Quality Measurements/i)).toBeInTheDocument();
      }
      expect(screen.getByText(/Grad-CAM attention maps:/i)).toBeInTheDocument();

      if (sc.id === 'green_low_score') {
        expect(
          screen.getByText(/Important limitation: GREEN does not mean healthy or cancer-free/i)
        ).toBeInTheDocument();
        expect(screen.getByText(/73\.4%/)).toBeInTheDocument();
        expect(screen.queryByText(/all clear/i)).not.toBeInTheDocument();
      }

      unmount();
    }
  });

  it('distinguishes AMBER subtypes clearly', () => {
    const qualityRec = makeRecord('amber_poor_quality');
    const { rerender } = render(
      <TriageResultPanel record={qualityRec} onPrint={vi.fn()} onResetForNew={vi.fn()} />
    );
    expect(screen.getByText(/Image quality gate did not pass/i)).toBeInTheDocument();
    expect(screen.getByText(/Detected image issues/i)).toBeInTheDocument();

    const oodRec = makeRecord('amber_not_oral');
    rerender(<TriageResultPanel record={oodRec} onPrint={vi.fn()} onResetForNew={vi.fn()} />);
    expect(
      screen.getByText(/Photograph does not match oral-cavity reference images/i)
    ).toBeInTheDocument();

    const uncertainRec = makeRecord('amber_uncertain');
    rerender(<TriageResultPanel record={uncertainRec} onPrint={vi.fn()} onResetForNew={vi.fn()} />);
    expect(screen.getByText(/Model score lies in the uncertain zone/i)).toBeInTheDocument();

    const unreadableRec = makeRecord('amber_unreadable');
    rerender(<TriageResultPanel record={unreadableRec} onPrint={vi.fn()} onResetForNew={vi.fn()} />);
    expect(screen.getByText(/Image file could not be decoded/i)).toBeInTheDocument();
  });

  it('renders PrintableSummary as Research Triage Summary (never diagnostic report)', () => {
    const rec = makeRecord('red_high_score');
    render(<PrintableSummary record={rec} />);
    expect(screen.getByText(/OralTriage — Research Triage Summary/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Not a Diagnostic Report or Medical Certificate/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/CASE-101/)).toBeInTheDocument();
  });
});

describe('Phase 2 UI Cleanliness & End-to-End Workbench Flow', () => {
  it('excludes developer clutter from header and Settings / About', async () => {
    const user = userEvent.setup();
    render(<App />);

    // Header must not show persistent DEMO MODE badge or Scenarios button
    expect(screen.queryByText(/DEMO MODE/i)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Scenarios' })).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Methodology & limitations/i })).toBeInTheDocument();

    // Settings / About must not expose backend endpoints, FormData, or dev toggles
    await user.click(screen.getByRole('button', { name: /Settings \/ About/i }));
    expect(screen.queryByText(/Backend Integration Readiness/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/\/v1\/oral-triage/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/FormData/i)).not.toBeInTheDocument();
    expect(screen.getByText('Preferences')).toBeInTheDocument();
    expect(screen.getByText('Privacy & Data Handling')).toBeInTheDocument();
    expect(screen.getByText('About this Research Prototype')).toBeInTheDocument();
  });

  it('supports upload, viewer controls, simulated assessment disclosure, and history without storing images', async () => {
    const user = userEvent.setup();
    render(<App />);

    const fileInput = screen.getByTestId('file-input') as HTMLInputElement;
    const sample = new File(['raw-bytes'], 'tongue-lesion.jpg', { type: 'image/jpeg' });
    await user.upload(fileInput, sample);

    const previewImg = screen.getByAltText(/Uploaded oral photograph preview: tongue-lesion\.jpg/i);
    fireEvent.load(previewImg);

    await user.click(screen.getByRole('button', { name: 'Zoom in' }));
    expect(screen.getByTestId('viewer-zoom-readout')).toHaveTextContent('125%');
    await user.click(screen.getByRole('button', { name: /Rotate 90 degrees clockwise/i }));
    expect(screen.getByTestId('viewer-rotation-readout')).toHaveTextContent('90°');
    await user.click(screen.getByRole('button', { name: /Reset/i }));
    expect(screen.getByTestId('viewer-zoom-readout')).toHaveTextContent('100%');
    expect(screen.getByTestId('viewer-rotation-readout')).toHaveTextContent('0°');

    // No fake mock attention heatmap button in viewer
    expect(screen.queryByRole('button', { name: /Attention \(Mock\)/i })).not.toBeInTheDocument();

    const runBtn = screen.getByRole('button', { name: /Run Research Assessment/i });
    expect(runBtn).toBeDisabled();
    await user.click(
      screen.getByRole('checkbox', {
        name: /I understand this is a simulated research triage prototype/i,
      })
    );
    expect(runBtn).toBeEnabled();
    await user.click(runBtn);

    await waitFor(() => {
      const resultRegion = screen.getByRole('region', { name: /Research triage result/i });
      expect(within(resultRegion).getByText(/Recapture or request expert review\./i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Simulated Fixture Result:/i)).toBeInTheDocument();

    // Verify localStorage history never stores image bytes or preview URLs
    const storedHistory = window.localStorage.getItem('oral_triage_demo_history_v1') ?? '';
    expect(storedHistory).not.toContain('blob:');
    expect(storedHistory).not.toContain('raw-bytes');

    await user.click(screen.getByRole('button', { name: /Assessment History/i }));
    const table = screen.getByRole('table');
    expect(within(table).getByText('tongue-lesion.jpg')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Delete record TRG-/i }));
    expect(screen.getByText(/No assessments recorded yet/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Methodology' }));
    expect(screen.getByText(/0\.977/)).toBeInTheDocument();
    expect(screen.getAllByText(/73\.4%/).length).toBeGreaterThanOrEqual(1);

    // Returning to New Assessment preserves in-memory image + active result
    await user.click(screen.getByRole('button', { name: 'New Assessment' }));
    expect(screen.getByAltText(/Uploaded oral photograph preview: tongue-lesion\.jpg/i)).toBeInTheDocument();
  });

  it('supports drag-and-drop, preview error fallback, dev fixture inspection, and history clear', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(
      'oral_triage_workbench_settings_v1',
      JSON.stringify({
        requirePreRunAcknowledgement: false,
        persistDemoHistory: true,
      })
    );

    render(<App />);

    const dropText = screen.getByText(/Select an oral cavity photograph/i);
    const dropzone = dropText.closest('div')!;
    const tiffFile = new File(['tiff-bytes'], 'intraoral-scan.tiff', { type: 'image/tiff' });
    fireEvent.drop(dropzone, { dataTransfer: { files: [tiffFile] } });

    const previewImg = screen.getByAltText(/Uploaded oral photograph preview: intraoral-scan\.tiff/i);
    fireEvent.error(previewImg);
    expect(screen.getByText(/Browser preview unavailable/i)).toBeInTheDocument();

    // Open dev fixtures via dev-only footer toggle
    await user.click(screen.getByRole('button', { name: /Dev fixtures/i }));
    expect(screen.getByText(/Developer Simulation Controls/i)).toBeInTheDocument();

    const inspectButtons = screen.getAllByRole('button', { name: /Inspect Fixture/i });
    await user.click(inspectButtons[0]); // RED

    await waitFor(() => {
      const resultRegion = screen.getByRole('region', { name: /Research triage result/i });
      expect(
        within(resultRegion).getByText(/Clinical assessment; not a confirmed cancer diagnosis\./i)
      ).toBeInTheDocument();
    });

    await user.click(screen.getAllByRole('button', { name: /Inspect Fixture/i })[5]); // GREEN
    await waitFor(() => {
      const resultRegion = screen.getByRole('region', { name: /Research triage result/i });
      expect(
        within(resultRegion).getByText(/Does not mean healthy or cancer-free\./i)
      ).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: /Assessment History/i }));
    await user.click(screen.getByRole('button', { name: 'RED' }));
    expect(screen.getByText(/High model score/i)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'ALL' }));
    await user.click(screen.getByRole('button', { name: /Clear Demo History/i }));
    await user.click(screen.getByRole('button', { name: /Confirm/i }));
    expect(screen.getByText(/No assessments recorded yet/i)).toBeInTheDocument();
  });
});
