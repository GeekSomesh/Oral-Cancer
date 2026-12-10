import { Info, Shield, SlidersHorizontal } from 'lucide-react';
import type { AppSettings } from '../types/triage';

interface SettingsPageProps {
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  onResetSettings: () => void;
  onOpenMethodology: () => void;
}

export function SettingsPage({
  settings,
  onUpdateSettings,
  onResetSettings,
  onOpenMethodology,
}: SettingsPageProps) {
  return (
    <div className="no-print mx-auto max-w-3xl space-y-6 pb-8">
      <div className="border-b border-border pb-4">
        <h1 className="font-serif text-2xl sm:text-[28px] font-medium tracking-tight text-ink">
          Settings &amp; About
        </h1>
        <p className="mt-1 text-sm text-ink-secondary">
          Manage local workbench preferences, review browser privacy boundaries, and read about
          this research prototype.
        </p>
      </div>

      {/* 1. User Preferences */}
      <section className="rounded-md border border-border bg-surface p-5 space-y-4">
        <div className="flex items-center gap-2 border-b border-border pb-3">
          <SlidersHorizontal className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-base font-semibold text-ink">Preferences</h2>
        </div>

        <label className="flex items-start justify-between gap-4 cursor-pointer">
          <div>
            <p className="text-sm font-medium text-ink">
              Require pre-assessment confirmation
            </p>
            <p className="text-xs text-ink-secondary">
              Displays an acknowledgement checkbox confirming non-diagnostic research use before
              starting an assessment.
            </p>
          </div>
          <input
            type="checkbox"
            checked={settings.requirePreRunAcknowledgement}
            onChange={(e) =>
              onUpdateSettings({ requirePreRunAcknowledgement: e.target.checked })
            }
            className="mt-1 h-4 w-4 accent-accent"
          />
        </label>

        <label className="flex items-start justify-between gap-4 border-t border-border pt-4 cursor-pointer">
          <div>
            <p className="text-sm font-medium text-ink">
              Save non-identifying assessment log in this browser
            </p>
            <p className="text-xs text-ink-secondary">
              Retains session summary metadata (filename, optional reference ID, timestamp, and
              triage indicator) across reloads. Uploaded photographs are never saved.
            </p>
          </div>
          <input
            type="checkbox"
            checked={settings.persistDemoHistory}
            onChange={(e) => onUpdateSettings({ persistDemoHistory: e.target.checked })}
            className="mt-1 h-4 w-4 accent-accent"
          />
        </label>

        <div className="border-t border-border pt-4">
          <button
            type="button"
            onClick={onResetSettings}
            className="rounded border border-border-strong bg-surface px-3 py-1.5 text-xs font-medium text-ink-secondary hover:bg-surface-subtle hover:text-ink"
          >
            Restore Default Preferences
          </button>
        </div>
      </section>

      {/* 2. Privacy & Data Handling */}
      <section className="rounded-md border border-border bg-surface p-5 space-y-2.5">
        <div className="flex items-center gap-2 border-b border-border pb-3">
          <Shield className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-base font-semibold text-ink">Privacy &amp; Data Handling</h2>
        </div>
        <p className="text-xs leading-relaxed text-ink-secondary">
          Oral cavity photographs are sensitive health-related images. In this frontend-only phase,
          selected photographs remain strictly inside local browser memory via temporary object URLs
          and are revoked when replaced, cleared, or when the tab closes.
        </p>
        <p className="text-xs leading-relaxed text-ink-secondary">
          No photographs are transmitted to external servers, and no images are stored in{' '}
          <code className="font-mono text-ink">localStorage</code>. Do not enter patient names,
          phone numbers, dates of birth, or personally identifiable information into the optional
          reference identifier field.
        </p>
      </section>

      {/* 3. About this Research Prototype */}
      <section className="rounded-md border border-border bg-surface p-5 space-y-3">
        <div className="flex items-center gap-2 border-b border-border pb-3">
          <Info className="h-4 w-4 text-accent" aria-hidden="true" />
          <h2 className="text-base font-semibold text-ink">About this Research Prototype</h2>
        </div>
        <p className="text-xs leading-relaxed text-ink-secondary">
          <strong>OralTriage</strong> is a research-oriented clinical imaging workbench built around
          a prototype three-state oral photograph triage system (<strong className="font-mono">RED</strong>,{' '}
          <strong className="font-mono">AMBER</strong>, <strong className="font-mono">GREEN</strong>).
          In this phase, assessments run against predefined simulated fixtures to evaluate workflow,
          safety communication, and interpretability—live ML model inference is not yet connected.
        </p>
        <p className="text-xs leading-relaxed text-ink-secondary">
          The system is not a medical device and cannot diagnose or rule out oral cancer or oral
          potentially malignant disorders (OPMD). Any persistent ulcer, red/white patch, lump, or
          non-healing sore (&gt; 2 weeks) should be examined in person by a dentist or doctor.
        </p>
        <div>
          <button
            type="button"
            onClick={onOpenMethodology}
            className="font-mono text-xs text-accent hover:underline"
          >
            Methodology &amp; limitations &rarr;
          </button>
        </div>
      </section>
    </div>
  );
}
