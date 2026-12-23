import { motion } from 'framer-motion'
import { Activity, AlertTriangle, CheckCircle2, Clock, ShieldAlert } from 'lucide-react'
import type { LiveSnapshot } from '../types/api'

type StageKey = 'monitoring' | 'stage1' | 'stage2' | 'resolved'

export function VerificationStateMachine({ snapshot }: { snapshot: LiveSnapshot | null }) {
  const decisions = snapshot?.decisions ?? []
  const lastDec = decisions.length > 0 ? decisions[decisions.length - 1] : null
  const raisedCount = snapshot?.alerts_raised?.length ?? 0
  const hasPendingEnd = Boolean(snapshot?.pending_resolved_at_end)

  let activeStage: StageKey = 'monitoring'
  let outcomeLabel = 'Normal / Idle Monitoring'
  let outcomeTone: 'emerald' | 'amber' | 'red' = 'emerald'

  if (raisedCount > 0) {
    activeStage = 'resolved'
    outcomeLabel = 'Suspected fall: human check required'
    outcomeTone = 'red'
  } else if (hasPendingEnd || lastDec?.verification_status?.toLowerCase().includes('uncertain')) {
    activeStage = 'resolved'
    outcomeLabel = 'Uncertain (incomplete horizon / low quality)'
    outcomeTone = 'amber'
  } else if (lastDec?.verification_status?.toLowerCase().includes('reject')) {
    activeStage = 'resolved'
    outcomeLabel = 'Rejected by Stage 2 consistency check'
    outcomeTone = 'emerald'
  } else if (lastDec?.verification_status?.toLowerCase().includes('track')) {
    activeStage = 'stage2'
    outcomeLabel = 'Tracking post-event follow windows'
    outcomeTone = 'amber'
  } else if (lastDec?.verification_status?.toLowerCase().includes('candidate')) {
    activeStage = 'stage1'
    outcomeLabel = 'Stage 1 candidate flagged'
    outcomeTone = 'amber'
  }

  const stages: Array<{
    key: StageKey
    title: string
    subtitle: string
    icon: typeof Activity
  }> = [
    {
      key: 'monitoring',
      title: 'Monitoring',
      subtitle: 'Continuous CSI windowing',
      icon: Activity,
    },
    {
      key: 'stage1',
      title: 'Stage 1 Candidate',
      subtitle: snapshot?.active_stage1_rule ?? 'signal_only',
      icon: AlertTriangle,
    },
    {
      key: 'stage2',
      title: 'Stage 2 Verification',
      subtitle: '5-window consistency check',
      icon: Clock,
    },
    {
      key: 'resolved',
      title: 'Decision Outcome',
      subtitle: outcomeLabel,
      icon: outcomeTone === 'red' ? ShieldAlert : outcomeTone === 'amber' ? AlertTriangle : CheckCircle2,
    },
  ]

  return (
    <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">Two-Stage Verification Pipeline</h3>
          <p className="text-xs text-slate-400">
            Live state reflects actual backend snapshot decisions — no fabricated detections.
          </p>
        </div>
        <span
          className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${
            outcomeTone === 'red'
              ? 'border-red-500/40 bg-red-500/15 text-red-300'
              : outcomeTone === 'amber'
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                : 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
          }`}
        >
          {outcomeLabel}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {stages.map((st, idx) => {
          const Icon = st.icon
          const isCurrent = st.key === activeStage
          const accentClass = isCurrent
            ? outcomeTone === 'red' && st.key === 'resolved'
              ? 'border-red-500/60 bg-red-500/10 text-red-200'
              : outcomeTone === 'amber' && st.key === 'resolved'
                ? 'border-amber-500/60 bg-amber-500/10 text-amber-200'
                : 'border-cyan-400/60 bg-cyan-500/10 text-cyan-100'
            : 'border-[#1E2E47] bg-[#0C1524] text-slate-400'
          return (
            <motion.div
              key={st.key}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: idx * 0.05 }}
              className={`relative rounded-xl border p-3.5 transition-colors ${accentClass}`}
            >
              <div className="mb-1.5 flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-md bg-white/5 font-mono text-[11px] font-semibold">
                  {idx + 1}
                </span>
                <Icon className="h-4 w-4 shrink-0" />
                <span className="text-xs font-semibold">{st.title}</span>
              </div>
              <p className="truncate text-[11px] opacity-80">{st.subtitle}</p>
            </motion.div>
          )
        })}
      </div>
    </div>
  )
}
