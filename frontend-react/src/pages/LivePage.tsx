import { useCallback, useEffect, useState } from 'react'
import { Loader2, Play, Radio, RefreshCw } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import { RuleBadge, SourceBadge } from '../components/Badges'
import { SignalChart } from '../components/SignalChart'
import { VerificationStateMachine } from '../components/VerificationStateMachine'
import { ActivityTimeline } from '../components/ActivityTimeline'
import type { DataSourceType, DatasetFile, LiveSnapshot } from '../types/api'

export function LivePage() {
  const { token, user } = useAuth()
  const canReplay = user?.role === 'admin' || user?.role === 'reviewer'

  const [snapshot, setSnapshot] = useState<LiveSnapshot | null>(null)
  const [files, setFiles] = useState<DatasetFile[]>([])
  const [seed, setSeed] = useState(101)
  const [duration, setDuration] = useState(45)
  const [selectedFile, setSelectedFile] = useState('')
  const [sourceLabel, setSourceLabel] = useState<DataSourceType>('PUBLIC DATASET')
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    try {
      const [live, ds] = await Promise.all([api.liveLatest(token), api.datasets(token)])
      setSnapshot(live.snapshot)
      const eligible = ds.files.filter((f) => !f.exceeds_20mb_limit && (f.name.endsWith('.csv') || f.name.endsWith('.jsonl')))
      setFiles(eligible)
      if (!selectedFile && eligible.length > 0) setSelectedFile(eligible[0].path)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load live state.')
    } finally {
      setLoading(false)
    }
  }, [token, selectedFile])

  useEffect(() => {
    void load()
  }, [load])

  const runSim = async () => {
    if (!token) return
    setRunning(true)
    setError(null)
    setMessage(null)
    try {
      const snap = await api.triggerSimulatedReplay(token, seed, duration)
      setSnapshot(snap)
      setMessage(
        `Simulated replay ${snap.session_id} completed (${snap.decisions.length} windows, ${snap.alerts_raised.length} alert(s) raised).`,
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Simulated replay failed.')
    } finally {
      setRunning(false)
    }
  }

  const runFile = async () => {
    if (!token || !selectedFile) return
    setRunning(true)
    setError(null)
    setMessage(null)
    try {
      const snap = await api.triggerFileReplay(token, selectedFile, sourceLabel)
      setSnapshot(snap)
      setMessage(
        `File replay ${snap.session_id} completed (${snap.decisions.length} windows, ${snap.alerts_raised.length} alert(s) raised).`,
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'File replay failed.')
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Live hardware disclaimer */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-4">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-500/30 bg-amber-500/10 text-amber-300">
            <Radio className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-semibold text-slate-100">
              Hardware Streaming: <span className="font-mono text-amber-300">PENDING</span>
            </div>
            <p className="text-xs text-slate-400">
              Snapshots below represent completed offline replays — not continuous live ESP32-S3 hardware streams.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-1.5 text-xs text-slate-300 hover:border-cyan-400/40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Snapshot
        </button>
      </div>

      {/* Replay controls */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="text-sm font-semibold text-slate-100">Run SIMULATED Fall-Like Replay</h3>
          <p className="mt-1 text-xs text-slate-400">
            Generates synthetic CSI frames (labeled <span className="font-mono">SIMULATED</span>) through preprocessing, 32 features, and Stage 1/2 verification.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-slate-400">Duration (s)</label>
              <input
                type="number"
                min={10}
                max={180}
                value={duration}
                onChange={(e) => setDuration(Number(e.target.value))}
                className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
              />
            </div>
          </div>
          <button
            type="button"
            disabled={!canReplay || running}
            onClick={() => void runSim()}
            className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {canReplay ? 'Run SIMULATED Replay' : 'Reviewer/Admin Role Required'}
          </button>
        </div>

        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="text-sm font-semibold text-slate-100">Replay Saved Dataset File</h3>
          <p className="mt-1 text-xs text-slate-400">
            Replays eligible <span className="font-mono">&le; 20 MB</span> recordings under <span className="font-mono">datasets/</span>. Replayed <span className="font-mono">REAL</span> files remain marked <span className="font-mono">is_replay=true</span>.
          </p>
          <div className="mt-4 space-y-3">
            <select
              value={selectedFile}
              onChange={(e) => setSelectedFile(e.target.value)}
              disabled={files.length === 0}
              className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
            >
              {files.length === 0 ? (
                <option value="">No eligible replay files found</option>
              ) : (
                files.map((f) => (
                  <option key={f.path} value={f.path}>
                    [{f.category}] {f.name} ({f.size_mb} MB)
                  </option>
                ))
              )}
            </select>
            <select
              value={sourceLabel}
              onChange={(e) => setSourceLabel(e.target.value as DataSourceType)}
              className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
            >
              <option value="PUBLIC DATASET">PUBLIC DATASET</option>
              <option value="SIMULATED">SIMULATED</option>
              <option value="REAL">REAL (replay only)</option>
            </select>
          </div>
          <button
            type="button"
            disabled={!canReplay || running || !selectedFile}
            onClick={() => void runFile()}
            className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl border border-indigo-400/40 bg-indigo-500/20 px-4 py-2 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/30 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            Replay Selected File
          </button>
        </div>
      </div>

      {message && (
        <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
          {error}
        </div>
      )}

      {/* Signal chart */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Raw vs. Processed CSI Amplitude (Subcarrier #0)
            </h3>
            {snapshot && (
              <p className="mt-0.5 text-xs text-slate-400">
                Session <span className="font-mono">{snapshot.session_id}</span> · Model:{' '}
                <span className="font-mono">{snapshot.model_version}</span> · {snapshot.classifier_note}
              </p>
            )}
          </div>
          {snapshot && (
            <div className="flex flex-wrap items-center gap-2">
              <SourceBadge sourceType={snapshot.source_type} isReplay={snapshot.is_replay} />
              <RuleBadge rule={snapshot.active_stage1_rule} />
            </div>
          )}
        </div>
        <SignalChart snapshot={snapshot} height={360} />
      </div>

      <VerificationStateMachine snapshot={snapshot} />

      <ActivityTimeline snapshot={snapshot} />

      {/* Explicit explanation for short clips vs Stage 2 verification */}
      {snapshot && snapshot.decisions.length > 0 && snapshot.decisions.length <= 5 && snapshot.alerts_raised.length === 0 && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <strong>Short Clip Notice (Classification vs. Stage 2 Alert):</strong> This recording
          produced only <span className="font-mono">{snapshot.decisions.length}</span> sliding
          window(s), which is shorter than Stage 2&rsquo;s 5-window temporal verification horizon
          (~4.5 s). Available per-window model classification results are displayed in the table
          below; no Stage 2 verified suspected-fall alert can be issued without sufficient
          post-event follow windows.
        </div>
      )}

      {/* Recent Window Decisions */}
      {snapshot && snapshot.decisions.length > 0 && (
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-100">
            Recent Window Decisions (latest 15 of {snapshot.decisions.length})
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Window</th>
                  <th className="py-2 pr-3">Activity</th>
                  <th className="py-2 pr-3">Confidence</th>
                  <th className="py-2 pr-3">Quality</th>
                  <th className="py-2 pr-3">Verification</th>
                  <th className="py-2">Decision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {snapshot.decisions.slice(-15).reverse().map((d) => (
                  <tr key={d.window_id} className="font-mono text-[11px] text-slate-300">
                    <td className="py-2 pr-3">{d.window_id}</td>
                    <td className="py-2 pr-3 text-cyan-300">{d.predicted_activity}</td>
                    <td className="py-2 pr-3">{d.confidence_category} ({Number(d.confidence_score).toFixed(2)})</td>
                    <td className="py-2 pr-3">{Number(d.signal_quality).toFixed(3)}</td>
                    <td className="py-2 pr-3">{d.verification_status}</td>
                    <td className="py-2">{d.final_decision}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
