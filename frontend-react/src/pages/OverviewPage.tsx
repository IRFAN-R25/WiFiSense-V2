import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  HardDrive,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Upload,
} from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import { ReviewStatusBadge, RuleBadge, SourceBadge } from '../components/Badges'
import { SignalChart } from '../components/SignalChart'
import { VerificationStateMachine } from '../components/VerificationStateMachine'
import { ActivityTimeline } from '../components/ActivityTimeline'
import type { PageId } from '../components/AppShell'
import type { DataSourceType, LiveSnapshot, OverviewResponse } from '../types/api'

export function OverviewPage({ onNavigate }: { onNavigate?: (page: PageId) => void }) {
  const { token, user } = useAuth()
  const isAdmin = user?.role === 'admin'
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [overview, setOverview] = useState<OverviewResponse | null>(null)
  const [snapshot, setSnapshot] = useState<LiveSnapshot | null>(null)
  const [uploadSource, setUploadSource] = useState<DataSourceType>('PUBLIC DATASET')
  const [loading, setLoading] = useState(true)
  const [detectStage, setDetectStage] = useState<string | null>(null)
  const [detectResult, setDetectResult] = useState<{
    tone: 'success' | 'uncertain' | 'alert' | 'error'
    title: string
    detail: string
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError(null)
    try {
      const [ov, live] = await Promise.all([api.overview(token), api.liveLatest(token)])
      setOverview(ov)
      setSnapshot(live.snapshot)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load overview data.')
    } finally {
      setLoading(false)
    }
  }, [token])

  useEffect(() => {
    void load()
  }, [load])

  const handleFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file || !token) return

    setDetectResult(null)
    setDetectStage('Validating & uploading CSV...')
    try {
      const uploaded = await api.uploadDataset(token, file, uploadSource)
      setDetectStage('Analyzing CSI signal & Stage 1/2 verification...')
      const snap = await api.triggerFileReplay(token, uploaded.path, uploadSource)
      setSnapshot(snap)
      const ov = await api.overview(token)
      setOverview(ov)

      const lastD = snap.decisions.at(-1)
      if (snap.alerts_raised.length > 0) {
        setDetectResult({
          tone: 'alert',
          title: snap.alerts_raised[0].alert_text,
          detail: `${file.name} (${uploaded.frames_validated} frames, ${snap.decisions.length} windows, ${snap.active_stage1_rule}) — ${snap.alerts_raised.length} Stage 2 verified alert(s) raised.`,
        })
      } else if (snap.pending_resolved_at_end) {
        setDetectResult({
          tone: 'uncertain',
          title: 'Verification Incomplete (UNCERTAIN)',
          detail: `${file.name} (${uploaded.frames_validated} frames, ${snap.decisions.length} windows, ${snap.active_stage1_rule}) ended before Stage 2 could complete 5 follow windows. No alert raised.`,
        })
      } else if (snap.decisions.length <= 5) {
        setDetectResult({
          tone: 'uncertain',
          title: `Short Clip Analyzed — ${lastD?.predicted_activity ?? 'unknown'}`,
          detail: `${file.name} (${uploaded.frames_validated} frames, ${snap.decisions.length} window(s)) is shorter than Stage 2's 5-window verification horizon (~4.5 s). Showing classification result only; no Stage 2 alert raised.`,
        })
      } else {
        setDetectResult({
          tone: 'success',
          title: `Analysis Complete — ${lastD?.predicted_activity ?? 'normal'}`,
          detail: `${file.name} (${uploaded.frames_validated} frames, ${snap.decisions.length} windows, ${snap.active_stage1_rule}). No suspected-fall alerts raised.`,
        })
      }
    } catch (err) {
      setDetectResult({
        tone: 'error',
        title: 'CSV Validation / Analysis Failed',
        detail: err instanceof Error ? err.message : 'Unable to upload or analyze the selected CSV.',
      })
    } finally {
      setDetectStage(null)
    }
  }

  if (loading && !overview) {
    return (
      <div className="flex h-64 items-center justify-center gap-2 text-sm text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
        Loading overview metrics...
      </div>
    )
  }

  if (error || !overview) {
    return (
      <div className="rounded-2xl border border-red-500/30 bg-red-500/10 p-6 text-sm text-red-200">
        <p className="font-semibold">Unable to load overview</p>
        <p className="mt-1 text-xs opacity-90">{error ?? 'No overview payload returned.'}</p>
        <button
          type="button"
          onClick={() => void load()}
          className="mt-3 rounded-lg border border-red-400/40 px-3 py-1.5 text-xs font-medium hover:bg-red-500/20"
        >
          Retry
        </button>
      </div>
    )
  }

  const rx = overview.receiver
  const stats = overview.alert_stats
  const modelMissing = overview.active_model.version === 'none'
  const lastDec = snapshot?.decisions?.at(-1) ?? null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <RuleBadge rule={overview.stage1_rule} />
          {snapshot ? (
            <SourceBadge sourceType={snapshot.source_type} isReplay={snapshot.is_replay} />
          ) : (
            <span className="rounded-full border border-slate-600/50 bg-slate-700/20 px-2.5 py-0.5 font-mono text-[11px] text-slate-400">
              NO STREAM LOADED
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="CSV Source Type"
            value={uploadSource}
            onChange={(e) => setUploadSource(e.target.value as DataSourceType)}
            disabled={Boolean(detectStage) || !isAdmin}
            className="rounded-xl border border-[#1E2E47] bg-[#111C2E] px-2.5 py-1.5 font-mono text-[11px] text-slate-200 disabled:opacity-50"
          >
            <option value="PUBLIC DATASET">PUBLIC DATASET</option>
            <option value="SIMULATED">SIMULATED</option>
            <option value="REAL">REAL (replay)</option>
          </select>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.jsonl"
            onChange={(e) => void handleFileSelected(e)}
            className="hidden"
          />
          <button
            type="button"
            disabled={!isAdmin || Boolean(detectStage)}
            title={!isAdmin ? 'Admin role required to upload CSV files' : 'Upload CSV and immediately run CSI detection'}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {detectStage ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
            {detectStage ? 'Analyzing...' : isAdmin ? 'Upload & Detect' : 'Upload (Admin Only)'}
          </button>
          <button
            type="button"
            onClick={() => void load()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#1E2E47] bg-[#111C2E] px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-cyan-400/40 hover:text-cyan-200"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {detectStage && (
        <div className="flex items-center gap-2.5 rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-200">
          <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
          <span>{detectStage}</span>
        </div>
      )}

      {detectResult && (
        <div
          role={detectResult.tone === 'error' ? 'alert' : 'status'}
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-xs ${
            detectResult.tone === 'alert'
              ? 'border-red-500/45 bg-red-500/12 text-red-200'
              : detectResult.tone === 'uncertain'
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : detectResult.tone === 'error'
                  ? 'border-red-500/40 bg-red-500/10 text-red-200'
                  : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
          }`}
        >
          <div className="flex items-start gap-2.5">
            {detectResult.tone === 'alert' ? (
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            ) : detectResult.tone === 'uncertain' ? (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            ) : detectResult.tone === 'error' ? (
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            ) : (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
            )}
            <div>
              <div className="font-semibold">{detectResult.title}</div>
              <div className="mt-0.5 opacity-90">{detectResult.detail}</div>
            </div>
          </div>
          {onNavigate && detectResult.tone === 'alert' && (
            <button
              type="button"
              onClick={() => onNavigate('alerts')}
              className="shrink-0 rounded-lg border border-red-400/40 px-2.5 py-1 text-[11px] font-medium hover:bg-red-500/20"
            >
              View Alerts
            </button>
          )}
        </div>
      )}

      {modelMissing && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <strong>No trained model loaded (`model.joblib` missing or unverified).</strong> Running
            safely in <span className="font-mono">signal_only</span> Stage 1 fallback mode.
          </div>
        </div>
      )}

      {/* Top KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>CSV Data Source</span>
            <HardDrive className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-50">READY</div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            {snapshot ? snapshot.source_type : 'Manual CSV Upload'} · Software-only
          </div>
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Active ML Model</span>
            <Cpu className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-2 break-all font-mono text-sm font-bold leading-snug text-slate-50">
            {overview.active_model.version}
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            {overview.active_model.model_name} · {overview.stage1_rule}
          </div>
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Latest Activity</span>
            <Activity className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-50">
            {overview.current_activity}
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            Quality: {lastDec ? Number(lastDec.signal_quality).toFixed(3) : '—'} · Conf:{' '}
            {lastDec ? lastDec.confidence_category : '—'}
          </div>
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Alerts (REAL / Replay)</span>
            <ShieldAlert className="h-4 w-4 text-red-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-50">
            {stats.real_alerts}{' '}
            <span className="text-base font-medium text-slate-400">/ {stats.replay_alerts}</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            Unreviewed: {stats.unreviewed_alerts} · REAL FA: {stats.real_false_alarms}
          </div>
        </div>
      </div>

      {/* Main CSI Signal Chart */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">CSI Amplitude Overview</h2>
            <p className="text-xs text-slate-400">
              {snapshot
                ? `Showing snapshot from ${snapshot.session_id} (${snapshot.is_replay ? 'replay' : 'live'}) — not continuous hardware streaming.`
                : 'Hardware disconnected. Run a replay on Live Monitoring to inspect real CSI samples.'}
            </p>
          </div>
          {snapshot && (
            <SourceBadge sourceType={snapshot.source_type} isReplay={snapshot.is_replay} />
          )}
        </div>
        <SignalChart snapshot={snapshot} height={310} />
      </div>

      {/* Two-stage verification state machine */}
      <VerificationStateMachine snapshot={snapshot} />

      {/* Post-fall movement status & timestamped activity timeline */}
      <ActivityTimeline snapshot={snapshot} />

      {/* Bottom cards: Latest Event + Hardware Details */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">Latest Event</h3>
          {overview.latest_event ? (
            <div className="space-y-2.5 rounded-xl border border-[#1E2E47] bg-[#0B1424] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <SourceBadge
                  sourceType={overview.latest_event.source_type}
                  isReplay={overview.latest_event.is_replay}
                />
                <ReviewStatusBadge status={overview.latest_event.review_status} />
              </div>
              <p className="text-sm font-semibold text-red-200">{overview.latest_event.alert_text}</p>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px] text-slate-400">
                <span>Time: {overview.latest_event.created_at_utc}</span>
                <span>Rule: {overview.latest_event.stage1_rule}</span>
                <span>Model: {overview.latest_event.model_version}</span>
                <span>Quality: {overview.latest_event.signal_quality}</span>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">No events recorded yet.</p>
          )}
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <div className="mb-3 flex items-center gap-2">
            <HardDrive className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">Hardware Capabilities</h3>
          </div>
          <div className="grid grid-cols-2 gap-2.5 font-mono text-[11px]">
            <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
              <span className="text-slate-500">CSI Available</span>
              <div className="mt-0.5 text-slate-200">{String(rx.csi_available)}</div>
            </div>
            <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
              <span className="text-slate-500">Packet Rate</span>
              <div className="mt-0.5 text-amber-300">{rx.packet_rate_status}</div>
            </div>
            <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
              <span className="text-slate-500">Phase Enabled</span>
              <div className="mt-0.5 text-slate-200">{String(rx.phase_available)} (PENDING)</div>
            </div>
            <div className="rounded-lg border border-[#1E2E47] bg-[#0B1424] p-2.5">
              <span className="text-slate-500">AoA Supported</span>
              <div className="mt-0.5 text-slate-200">{String(rx.aoa_supported)}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
