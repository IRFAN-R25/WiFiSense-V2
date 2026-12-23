import { Radio, Database, Cpu, ShieldAlert, CheckCircle2, AlertTriangle } from 'lucide-react'

export function SourceBadge({
  sourceType,
  isReplay,
}: {
  sourceType: string
  isReplay?: boolean | number
}) {
  const replay = Boolean(isReplay) || sourceType !== 'REAL'
  if (!replay && sourceType === 'REAL') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-emerald-300">
        <Radio className="h-3 w-3" />
        LIVE REAL
      </span>
    )
  }
  const colorClass =
    sourceType === 'PUBLIC DATASET'
      ? 'border-indigo-400/40 bg-indigo-500/15 text-indigo-300'
      : 'border-cyan-400/40 bg-cyan-500/15 text-cyan-300'
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${colorClass}`}
    >
      <Database className="h-3 w-3" />
      REPLAY · {sourceType}
    </span>
  )
}

export function RuleBadge({ rule }: { rule: string }) {
  const isClf = rule === 'classifier_assisted'
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${
        isClf
          ? 'border-indigo-400/40 bg-indigo-500/15 text-indigo-300'
          : 'border-amber-400/40 bg-amber-500/15 text-amber-300'
      }`}
    >
      <Cpu className="h-3 w-3" />
      {rule}
    </span>
  )
}

export function ReviewStatusBadge({ status }: { status: string }) {
  if (status === 'confirmed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-red-500/40 bg-red-500/15 px-2.5 py-0.5 text-xs font-medium text-red-300">
        <ShieldAlert className="h-3 w-3" />
        Confirmed
      </span>
    )
  }
  if (status === 'false_alarm') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
        <CheckCircle2 className="h-3 w-3" />
        False Alarm
      </span>
    )
  }
  if (status === 'uncertain') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300">
        <AlertTriangle className="h-3 w-3" />
        Uncertain
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-slate-600/60 bg-slate-700/30 px-2.5 py-0.5 text-xs font-medium text-slate-300">
      Not Reviewed
    </span>
  )
}

export function DisclaimerBanner() {
  return (
    <div className="rounded-xl border border-amber-500/25 bg-amber-500/8 px-4 py-2.5 text-xs text-amber-200/90">
      <strong className="font-semibold text-amber-300">Research Prototype Notice:</strong> Local
      privacy-preserving research prototype — <strong>not</strong> a medical or emergency device.
      Detections indicate <em>&ldquo;Suspected fall: human check required&rdquo;</em>. Real ESP32-S3
      hardware accuracy remains <span className="font-mono font-semibold">PENDING</span>.
    </div>
  )
}
