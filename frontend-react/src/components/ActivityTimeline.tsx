import { Activity, AlertTriangle, Clock, ShieldAlert } from 'lucide-react'
import type { ActivityTimelineEntry, LiveSnapshot } from '../types/api'

interface Segment {
  state: string
  displayLabel: string
  startS: number
  endS: number
  count: number
  sourceMode: string
}

function groupIntoSegments(entries: ActivityTimelineEntry[]): Segment[] {
  const segs: Segment[] = []
  for (const e of entries) {
    const last = segs[segs.length - 1]
    if (last && last.state === e.state && last.displayLabel === e.display_label) {
      last.endS = e.elapsed_s
      last.count += 1
    } else {
      segs.push({
        state: e.state,
        displayLabel: e.display_label,
        startS: e.elapsed_s,
        endS: e.elapsed_s,
        count: 1,
        sourceMode: e.source_mode,
      })
    }
  }
  return segs
}

function stateBadgeClass(state: string): string {
  if (state === 'suspected_fall' || state === 'fall_like') {
    return 'border-red-500/45 bg-red-500/15 text-red-200'
  }
  if (state === 'post_fall_inactivity') {
    return 'border-amber-500/40 bg-amber-500/15 text-amber-200'
  }
  if (state === 'resumed_movement') {
    return 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
  }
  if (state === 'unknown') {
    return 'border-slate-500/40 bg-slate-700/30 text-slate-300'
  }
  if (state === 'inactivity' || state === 'empty' || state === 'standing') {
    return 'border-indigo-400/35 bg-indigo-500/12 text-indigo-200'
  }
  return 'border-cyan-400/35 bg-cyan-500/12 text-cyan-200'
}

export function ActivityTimeline({ snapshot }: { snapshot: LiveSnapshot | null }) {
  const entries = snapshot?.activity_timeline ?? []
  const pf = snapshot?.post_fall_status ?? null
  if (!snapshot || entries.length === 0) return null

  const segments = groupIntoSegments(entries)

  const statusText =
    pf?.status === 'movement_resumed_after_event'
      ? 'Movement resumed after event'
      : pf?.status === 'inactivity_after_event'
        ? 'Inactivity observed after event'
        : pf?.status === 'insufficient_post_fall_data'
          ? 'Insufficient post-fall data'
          : 'No suspected-fall event in recording'

  const statusColor =
    pf?.status === 'movement_resumed_after_event'
      ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-200'
      : pf?.status === 'inactivity_after_event'
        ? 'border-amber-500/35 bg-amber-500/10 text-amber-200'
        : 'border-[#1E2E47] bg-[#0B1424] text-slate-300'

  return (
    <div className="space-y-4">
      {/* Separate Post-Fall Movement Status Card */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {pf?.has_suspected_fall ? (
              <ShieldAlert className="h-4 w-4 text-red-400" />
            ) : (
              <Activity className="h-4 w-4 text-cyan-400" />
            )}
            <h3 className="text-sm font-semibold text-slate-100">Post-Fall Movement Status</h3>
          </div>
          <span className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${statusColor}`}>
            {statusText}
          </span>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2.5 font-mono text-[11px] sm:grid-cols-4">
          <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
            <span className="text-slate-500">Frames Analyzed</span>
            <div className="mt-0.5 text-slate-100">
              {snapshot.frames_total ?? '—'} {snapshot.truncated ? '(truncated)' : '(full)'}
            </div>
          </div>
          <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
            <span className="text-slate-500">Suspected Fall At</span>
            <div className="mt-0.5 text-red-300">
              {pf?.suspected_fall_elapsed_s != null ? `${pf.suspected_fall_elapsed_s.toFixed(2)}s` : 'None'}
            </div>
          </div>
          <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
            <span className="text-slate-500">Post-Fall Inactivity</span>
            <div className="mt-0.5 text-amber-300">
              {pf?.has_suspected_fall ? `${pf.inactivity_duration_s.toFixed(1)}s` : '—'}
            </div>
          </div>
          <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
            <span className="text-slate-500">Movement Resumed At</span>
            <div className="mt-0.5 text-emerald-300">
              {pf?.resumed_elapsed_s != null ? `${pf.resumed_elapsed_s.toFixed(2)}s` : '—'}
            </div>
          </div>
        </div>

        {pf?.has_suspected_fall && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/25 bg-amber-500/8 px-3 py-2 text-[11px] text-amber-200">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>
              <strong>Alert Preserved:</strong> {pf.note}
            </span>
          </div>
        )}
      </div>

      {/* Timestamped Activity Timeline */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">Timestamped Activity Timeline</h3>
          </div>
          <span className="font-mono text-[10px] text-slate-400">
            mode: {snapshot.active_stage1_rule} · {entries.length} windows · {segments.length} phase(s)
          </span>
        </div>

        <div className="space-y-2">
          {segments.map((seg, idx) => (
            <div
              key={`${seg.state}-${idx}`}
              className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3.5 py-2.5 text-xs"
            >
              <div className="flex items-center gap-2.5">
                <span className="font-mono text-[11px] text-slate-400">
                  {seg.startS.toFixed(1)}s – {seg.endS.toFixed(1)}s
                </span>
                <span
                  className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${stateBadgeClass(seg.state)}`}
                >
                  {seg.displayLabel}
                </span>
              </div>
              <span className="font-mono text-[10px] text-slate-500">
                {seg.count} window{seg.count === 1 ? '' : 's'}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
