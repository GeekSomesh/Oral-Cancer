import { MODEL_CONFIG_SUMMARY } from '../data/modelSpecs';

export function MethodologyPage() {
  const m = MODEL_CONFIG_SUMMARY;
  const ev = m.evaluationMetrics;

  return (
    <article className="no-print mx-auto max-w-4xl space-y-8 pb-8">
      <header className="border-b border-border pb-5">
        <span className="font-mono text-[11px] uppercase tracking-wider text-accent">
          System Documentation &amp; Limitations
        </span>
        <h1 className="mt-1 font-serif text-2xl sm:text-3xl font-medium tracking-tight text-ink">
          Pipeline Methodology, Evaluation &amp; Scope Limits
        </h1>
        <p className="mt-2 text-sm leading-relaxed text-ink-secondary">
          Technical summary of the oral-cavity photograph triage system implemented in{' '}
          <code className="font-mono text-ink">src/triage.py</code> and{' '}
          <code className="font-mono text-ink">models/triage_config.json</code>. All figures below
          reflect offline research evaluation on public and clinical photo collections—not
          prospective clinical trials.
        </p>
      </header>

      {/* 1. How the system works — inference pipeline */}
      <section className="space-y-3">
        <h2 className="font-serif text-xl font-medium text-ink">
          1. How the System Works — Inference Pipeline
        </h2>
        <div className="rounded-md border border-border bg-surface divide-y divide-border text-sm">
          <div className="p-4">
            <h3 className="font-semibold text-ink">
              Step 1 — Image Decoding &amp; Quality Gate (<code className="font-mono text-xs">src/quality.py</code>)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
              Images are decoded with EXIF orientation applied and downscaled to at most 1,024 px on
              the long side. On a 512 px working copy, deterministic checks reject photos that are
              too small (&lt; 128 px short side), under-exposed (mean gray &lt; 40 or &gt; 60% dark
              pixels), over-exposed (mean gray &gt; 225 or &gt; 35% clipped highlights), low-contrast
              (gray std &lt; 18), blurred (Laplacian variance &lt; 35), grayscale (colourfulness
              &lt; 8), or truncated. Failures return <strong className="font-mono">AMBER</strong>.
            </p>
          </div>
          <div className="p-4">
            <h3 className="font-semibold text-ink">
              Step 2 — Oral-Image Suitability Check (<code className="font-mono text-xs">src/embeddings.py</code>)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
              A frozen self-supervised <strong>DINOv2 ViT-S/14</strong> encoder (224 px, 384-dim
              embedding) computes the mean cosine similarity to the 5 nearest neighbours among 2,580
              development oral photos. Inputs below{' '}
              <code className="font-mono">{m.oodMinSimilarity}</code> (the 1st percentile of dev
              similarity) are flagged <strong className="font-mono">AMBER</strong> (
              <code className="font-mono">not_an_oral_cavity_image</code>).
            </p>
          </div>
          <div className="p-4">
            <h3 className="font-semibold text-ink">
              Step 3 — 15-Network CNN Ensemble + Test-Time Augmentation
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
              Accepted images (squashed to square input without centre-cropping, because lesions
              can appear anywhere) are evaluated by 3 architecture/resolution groups across 5
              cross-validation folds (15 networks total), averaging original and horizontally
              mirrored views for each network.
            </p>
          </div>
          <div className="p-4">
            <h3 className="font-semibold text-ink">
              Step 4 — Platt Calibration (<code className="font-mono text-xs">src/calibrate.py</code>)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
              The mean ensemble logit is mapped to <code className="font-mono">malignant_like_score</code>{' '}
              via Platt logistic scaling (<code className="font-mono">a = {m.calibration.a}</code>,{' '}
              <code className="font-mono">b = {m.calibration.b}</code>) fitted on out-of-fold
              development predictions ({m.calibration.devPrevalenceNote}).
            </p>
          </div>
          <div className="p-4">
            <h3 className="font-semibold text-ink">
              Step 5 — RED / AMBER / GREEN Triage Cut-offs
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
              Cut-offs were selected on cross-validated development data targeting &le; 5% of cancers
              called GREEN and &le; 5% of non-cancers flagged RED:
              <span className="mt-1.5 block font-mono text-ink">
                GREEN &lt; {m.thresholds.green_below} &le; AMBER &lt; {m.thresholds.red_at_or_above}{' '}
                &le; RED
              </span>
            </p>
          </div>
        </div>
      </section>

      {/* 2. Model architecture — ensemble and calibration */}
      <section className="space-y-3">
        <h2 className="font-serif text-xl font-medium text-ink">
          2. Model Architecture — Ensemble &amp; Calibration
        </h2>
        <div className="overflow-x-auto rounded-md border border-border bg-surface">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border bg-canvas/80 font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                <th className="px-4 py-2.5">Model Group</th>
                <th className="px-4 py-2.5">timm Backbone ID</th>
                <th className="px-4 py-2.5">Input Size</th>
                <th className="px-4 py-2.5">Folds</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {m.ensembleArchitectures.map((arch) => (
                <tr key={arch.folder}>
                  <td className="px-4 py-2.5 font-medium text-ink">{arch.name}</td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-ink-secondary">
                    {arch.timmId}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-ink tabular-nums">{arch.inputSize}</td>
                  <td className="px-4 py-2.5 font-mono text-ink tabular-nums">{arch.folds}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 3. Dataset and evaluation */}
      <section className="space-y-3">
        <h2 className="font-serif text-xl font-medium text-ink">
          3. Dataset &amp; Evaluation — Data Composition, Splits &amp; Metrics
        </h2>
        <p className="text-xs leading-relaxed text-ink-secondary">
          Trained and evaluated across <strong>{ev.datasetSourcesCount} public and clinical sources</strong>{' '}
          (web-collected Kaggle sets <em>zaidpy v1/v2</em> and <em>shivam</em>, plus clinical
          photo collections from India [Chandrashekar], Italy [PhotoMOCI], and Sri Lanka
          [Piyarathne et al.]). After byte-level, perceptual-hash, DINOv2, and SIFT
          de-duplication and patient-grouped splitting,{' '}
          <strong>{ev.cleanedBinaryTotal.toLocaleString()}</strong> unique binary photographs
          remained: <strong>{ev.devCount.toLocaleString()} development</strong> (5 folds) and{' '}
          <strong>{ev.heldOutTestCount} held-out test</strong> ({ev.heldOutTestCancers} cancer,{' '}
          {ev.heldOutTestNonCancers} non-cancer). Additionally,{' '}
          <strong>{ev.opmdTotal.toLocaleString()} OPMD</strong> (oral potentially malignant disorder)
          photographs were held out separately.
        </p>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="rounded-md border border-border bg-surface p-4 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
              Threshold-Free Discrimination
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-xs text-ink-secondary">Held-out Test ROC-AUC (n={ev.heldOutTestCount})</span>
              <span className="font-mono text-base font-semibold text-ink tabular-nums">
                {ev.heldOutRocAuc} <span className="text-[11px] font-normal text-ink-muted">(95% CI {ev.heldOutRocAucCi})</span>
              </span>
            </div>
            <div className="flex items-baseline justify-between">
              <span className="text-xs text-ink-secondary">Dev Out-of-Fold ROC-AUC (n={ev.devCount.toLocaleString()})</span>
              <span className="font-mono text-base font-semibold text-ink tabular-nums">
                {ev.oofRocAuc}
              </span>
            </div>
            <p className="pt-1 text-[11px] leading-relaxed text-ink-muted">
              ROC-AUC measures rank separation across all cut-offs in the study datasets—it is{' '}
              <strong>not</strong> diagnostic accuracy or a guarantee on unseen clinic populations.
            </p>
          </div>

          <div className="rounded-md border border-border bg-surface p-4 space-y-2">
            <div className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
              Complete-Pipeline Test Triage Breakdown
            </div>
            <ul className="space-y-1 text-xs text-ink-secondary tabular-nums">
              <li>
                Cancers flagged RED: <strong className="font-mono text-ink">{ev.testCancersFlaggedRed}</strong>{' '}
                | Not cleared as GREEN: <strong className="font-mono text-ink">{ev.testCancersNotGreen}</strong>{' '}
                | Called GREEN: <strong className="font-mono text-ink">{ev.testCancersGreen}</strong>
              </li>
              <li>
                Non-cancers called GREEN: <strong className="font-mono text-ink">{ev.testNonCancersGreen}</strong>{' '}
                | Flagged RED: <strong className="font-mono text-ink">{ev.testNonCancersRed}</strong>
              </li>
              <li>
                Total AMBER rate: <strong className="font-mono text-ink">{ev.testAmberRate}</strong>{' '}
                (1.9% quality, 0.6% OOD, 15.5% uncertain score)
              </li>
            </ul>
            <p className="pt-1 text-[11px] leading-relaxed text-ink-muted">
              Note: On Sri Lankan mobile-phone screening clinic photos, cancers scored lower (14 RED,
              11 AMBER, 2 GREEN out of 27).
            </p>
          </div>
        </div>
      </section>

      {/* 4. Limitations and responsible interpretation */}
      <section className="space-y-3">
        <h2 className="font-serif text-xl font-medium text-ink">
          4. Limitations &amp; Responsible Interpretation
        </h2>
        <div className="rounded-md border border-triage-amber-border bg-triage-amber-bg/50 p-5">
          <ul className="space-y-2.5 text-xs leading-relaxed text-ink list-disc pl-4">
            <li>
              <strong>Research prototype, not a medical device:</strong> No prospective clinical
              validation, biopsy-confirmed test cohort guarantee, or regulatory clearance exists.
              Never use this output to diagnose or exclude oral cancer.
            </li>
            <li>
              <strong>OPMD blind spot ({ev.opmdGreenRate} GREEN):</strong> In exploratory evaluation
              of {ev.opmdTotal.toLocaleString()} Sri Lankan OPMD photographs (leukoplakia, oral
              submucous fibrosis, lichen planus, erythroplakia), {ev.opmdGreenRate} received GREEN,{' '}
              {ev.opmdAmberRate} AMBER, and {ev.opmdRedRate} RED. The system is not an OPMD
              detector.
            </li>
            <li>
              <strong>GREEN never means healthy:</strong> Even on an accepted photo, GREEN means only
              that the prototype scored below {m.thresholds.green_below}. Persistent ulcers, patches,
              or lumps (&gt; 2 weeks) always require clinical examination.
            </li>
            <li>
              <strong>Calibrated score is not personal risk:</strong>{' '}
              <code className="font-mono">malignant_like_score</code> is calibrated on a ~24%
              cancer development set, not general-population prevalence.
            </li>
            <li>
              <strong>Dataset shift &amp; label noise:</strong> Web-sourced images contain watermarks
              and textbook framing; real-world clinics with different lighting, cameras, and patient
              populations may perform worse.
            </li>
            <li>
              <strong>No lesion segmentation or anatomical localisation:</strong> The model outputs
              a whole-image score only. Optional Grad-CAM visualises one of 15 models and can
              attend to teeth or the mouth opening rather than lesions.
            </li>
          </ul>
        </div>
      </section>
    </article>
  );
}
