import { ArrowRight, Cpu, Database, Lock, Radio, ShieldAlert, Waves } from 'lucide-react'

const PIPELINE_STEPS = [
  { title: 'CSI Acquisition', desc: 'ESP32-S3 Serial / File Playback / Simulator adapters', icon: Radio },
  { title: 'Validation', desc: 'Full-recording provenance, subcarrier & timestamp checks', icon: ShieldAlert },
  { title: 'Preprocessing', desc: 'Hampel outliers, Butterworth low-pass, 100 Hz resample', icon: Waves },
  { title: '32 Features', desc: 'Amplitude, spectral, spatial/PCA & temporal dynamics', icon: Database },
  { title: 'ML Classifier', desc: 'SHA-256 verified SVM-RBF / RF + signal_only fallback', icon: Cpu },
  { title: 'Stage 1 & 2', desc: 'Candidate + 5-window temporal consistency check', icon: Lock },
]

export function ArchitecturePage() {
  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-6">
        <h2 className="text-lg font-semibold text-slate-100">
          Signal-Processing &amp; Verification Architecture
        </h2>
        <p className="mt-1.5 text-sm text-slate-400">
          WiFiSense V2 performs privacy-preserving indoor motion analysis exclusively from Wi-Fi
          Channel State Information (CSI) amplitudes — with zero cameras, microphones, or wearables.
        </p>

        <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {PIPELINE_STEPS.map((step, i) => {
            const Icon = step.icon
            return (
              <div
                key={step.title}
                className="relative rounded-xl border border-[#1E2E47] bg-[#0B1424] p-4"
              >
                <div className="flex items-center justify-between">
                  <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-300">
                    <Icon className="h-4 w-4" />
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">STEP {i + 1}</span>
                </div>
                <h3 className="mt-3 text-sm font-semibold text-slate-100">{step.title}</h3>
                <p className="mt-1 text-xs text-slate-400">{step.desc}</p>
                {i < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="mt-2 hidden h-3.5 w-3.5 text-slate-600 lg:block" />
                )}
              </div>
            )
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="text-sm font-semibold text-slate-100">Privacy &amp; Security Approach</h3>
          <ul className="mt-3 space-y-2 text-xs text-slate-400">
            <li>• Local single-machine processing — no cloud audio/video streaming.</li>
            <li>• Argon2id password hashing + expiring HMAC-SHA256 Bearer tokens.</li>
            <li>• Role-Based Access Control (<span className="font-mono text-slate-200">admin</span>, <span className="font-mono text-slate-200">reviewer</span>, <span className="font-mono text-slate-200">viewer</span>).</li>
            <li>• Strict SHA-256 verification before loading any <span className="font-mono text-slate-200">model.joblib</span> bundle.</li>
            <li>• Full-recording upload validation, <span className="font-mono text-slate-200">20 MB</span> cap, and <span className="font-mono text-slate-200">.pkl</span> refusal.</li>
          </ul>
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="text-sm font-semibold text-slate-100">Known Limitations &amp; Pending Items</h3>
          <ul className="mt-3 space-y-2 text-xs text-slate-400">
            <li>• <strong className="text-amber-300">REAL hardware:</strong> Physical ESP32-S3-DevKitC-1 CSI capture remains <span className="font-mono">PENDING</span>.</li>
            <li>• <strong className="text-amber-300">Public benchmarks:</strong> Zenodo 7791532 verifies pipeline behavior only (no fall class); RS2002/WiFall is a single meeting room with short ~3 s clips.</li>
            <li>• <strong className="text-amber-300">Phase &amp; AoA:</strong> Raw ESP32-S3 CSI phase is disabled (<span className="font-mono">PENDING</span>); AoA is unsupported.</li>
            <li>• <strong className="text-amber-300">Alert wording:</strong> Always <em>&ldquo;Suspected fall: human check required&rdquo;</em> — never a medical claim.</li>
          </ul>
        </div>
      </div>
    </div>
  )
}
