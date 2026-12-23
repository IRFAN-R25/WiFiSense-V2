import React, { useCallback, useEffect, useState } from 'react'
import { Eye, Loader2, RefreshCw, Upload } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import { SourceBadge } from '../components/Badges'
import type { DataSourceType, DatasetPreviewResponse, DatasetsResponse } from '../types/api'

export function DatasetsPage() {
  const { token, user } = useAuth()
  const isAdmin = user?.role === 'admin'

  const [data, setData] = useState<DatasetsResponse | null>(null)
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null)
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadSource, setUploadSource] = useState<DataSourceType>('SIMULATED')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError(null)
    try {
      setData(await api.datasets(token))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load datasets.')
    } finally {
      setLoading(false)
    }
  }, [token])

  useEffect(() => {
    void load()
  }, [load])

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!token || !uploadFile) return
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const res = await api.uploadDataset(token, uploadFile, uploadSource)
      setMessage(
        `Uploaded safely as ${res.generated_filename} (${res.frames_validated} frames validated, ${res.source_type}).`,
      )
      setUploadFile(null)
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed validation.')
    } finally {
      setBusy(false)
    }
  }

  const handlePreview = async (path: string) => {
    if (!token) return
    setBusy(true)
    setError(null)
    try {
      setPreview(await api.previewDataset(token, path, 50))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preview failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-200">Datasets, Uploads &amp; Recorded Sessions</h2>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#1E2E47] bg-[#111C2E] px-3 py-1.5 text-xs text-slate-300 hover:border-cyan-400/40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
        </button>
      </div>

      {isAdmin ? (
        <form
          onSubmit={handleUpload}
          className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5"
        >
          <div className="mb-3 flex items-center gap-2">
            <Upload className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Upload Safe CSV / JSONL Recording (&le; 20 MB; .pkl forbidden)
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv,.jsonl"
              onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
              className="text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-cyan-200"
            />
            <select
              value={uploadSource}
              onChange={(e) => setUploadSource(e.target.value as DataSourceType)}
              className="rounded-lg border border-[#1E2E47] bg-[#0B1424] px-3 py-1.5 font-mono text-xs text-slate-200"
            >
              <option value="SIMULATED">SIMULATED</option>
              <option value="PUBLIC DATASET">PUBLIC DATASET</option>
              <option value="REAL">REAL</option>
            </select>
            <button
              type="submit"
              disabled={!uploadFile || busy}
              className="rounded-lg bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {busy ? 'Validating...' : 'Validate & Upload'}
            </button>
          </div>
        </form>
      ) : (
        <div className="rounded-xl border border-[#1E2E47] bg-[#111C2E] px-4 py-2.5 text-xs text-slate-400">
          Dataset uploads require the <span className="font-mono text-cyan-300">admin</span> role.
        </div>
      )}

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

      {/* Preview Table */}
      {preview && (
        <div className="rounded-2xl border border-cyan-500/30 bg-[#111C2E] p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-cyan-200">
              Preview: <span className="font-mono">{preview.path.split(/[\\/]/).pop()}</span> ({preview.preview_count} rows · {preview.source_type})
            </h3>
            <button
              type="button"
              onClick={() => setPreview(null)}
              className="text-xs text-slate-400 hover:text-slate-200"
            >
              Close
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  <th className="py-1.5 pr-3">Timestamp</th>
                  <th className="py-1.5 pr-3">Seq</th>
                  <th className="py-1.5 pr-3">Label</th>
                  <th className="py-1.5 pr-3">Subcarriers</th>
                  <th className="py-1.5">Amp Mean</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {preview.rows.slice(0, 20).map((r, i) => (
                  <tr key={i} className="font-mono text-[11px] text-slate-300">
                    <td className="py-1.5 pr-3">{r.timestamp_utc}</td>
                    <td className="py-1.5 pr-3">{r.seq_id ?? '—'}</td>
                    <td className="py-1.5 pr-3">{r.activity_label ?? '—'}</td>
                    <td className="py-1.5 pr-3">{r.subcarrier_count}</td>
                    <td className="py-1.5">{r.amp_mean ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Stored Files */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <h3 className="mb-3 text-sm font-semibold text-slate-100">Stored Dataset Files</h3>
        {loading && !data ? (
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> Loading files...
          </div>
        ) : (data?.files.length ?? 0) === 0 ? (
          <p className="text-xs text-slate-500">No stored dataset files found.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Category</th>
                  <th className="py-2 pr-3">Name</th>
                  <th className="py-2 pr-3">Size (MB)</th>
                  <th className="py-2 pr-3">UI Preview</th>
                  <th className="py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {data?.files.slice(0, 40).map((f) => (
                  <tr key={f.path} className="font-mono text-[11px] text-slate-300">
                    <td className="py-2 pr-3 text-indigo-300">{f.category}</td>
                    <td className="py-2 pr-3">{f.name}</td>
                    <td className="py-2 pr-3">{f.size_mb}</td>
                    <td className="py-2 pr-3">
                      {f.exceeds_20mb_limit ? (
                        <span className="text-amber-300">Blocked (&gt;20 MB)</span>
                      ) : (
                        <span className="text-emerald-300">Allowed</span>
                      )}
                    </td>
                    <td className="py-2">
                      {f.renderable_in_ui && (f.name.endsWith('.csv') || f.name.endsWith('.jsonl')) ? (
                        <button
                          type="button"
                          onClick={() => void handlePreview(f.path)}
                          className="inline-flex items-center gap-1 rounded border border-[#1E2E47] px-2 py-0.5 text-[11px] text-cyan-300 hover:bg-cyan-500/10"
                        >
                          <Eye className="h-3 w-3" /> Preview
                        </button>
                      ) : (
                        <span className="text-slate-600">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* DB Sessions */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <h3 className="mb-3 text-sm font-semibold text-slate-100">Database Sessions</h3>
        {(data?.sessions.length ?? 0) === 0 ? (
          <p className="text-xs text-slate-500">No replay or acquisition sessions recorded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Session ID</th>
                  <th className="py-2 pr-3">Provenance</th>
                  <th className="py-2 pr-3">Frames</th>
                  <th className="py-2 pr-3">Validated</th>
                  <th className="py-2">Started (UTC)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {data?.sessions.slice(0, 30).map((s) => (
                  <tr key={s.session_id} className="font-mono text-[11px] text-slate-300">
                    <td className="py-2 pr-3">{s.session_id}</td>
                    <td className="py-2 pr-3">
                      <SourceBadge sourceType={s.source_type} isReplay={s.is_replay} />
                    </td>
                    <td className="py-2 pr-3">{s.frame_count}</td>
                    <td className="py-2 pr-3">{s.validation_passed ? 'Yes' : 'No'}</td>
                    <td className="py-2">{s.started_at_utc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
