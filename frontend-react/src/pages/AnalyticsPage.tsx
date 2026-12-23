import { useCallback, useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Loader2 } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import type { AnalyticsResponse } from '../types/api'

export function AnalyticsPage() {
  const { token } = useAuth()
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    try {
      setData(await api.analytics(token))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load analytics.')
    } finally {
      setLoading(false)
    }
  }, [token])

  useEffect(() => {
    void load()
  }, [load])

  if (loading) {
    return (
      <div className="flex h-48 items-center justify-center gap-2 text-sm text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> Loading evaluation reports...
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="rounded-xl border border-red-500/35 bg-red-500/10 p-4 text-xs text-red-200">
        {error ?? 'No analytics data returned.'}
      </div>
    )
  }

  const modelsObj = data.phase4_evaluation?.models ?? {}
  const modelRows = Object.entries(modelsObj).map(([name, m]) => ({
    name,
    macro_f1: Number(m.macro_f1_raw_top_class.toFixed(4)),
    balanced_acc: Number(m.balanced_accuracy_raw_top_class.toFixed(4)),
    accepted_acc: Number(m.accepted_accuracy.toFixed(4)),
    rejection_rate: Number(m.rejection_rate.toFixed(4)),
    latency_ms: Number(m.latency_mean_ms.toFixed(2)),
    fall_status: m.fall_detection_status,
  }))

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        {data.banners.map((b) => (
          <div
            key={b}
            className="rounded-xl border border-indigo-400/25 bg-indigo-500/10 px-4 py-2 text-xs text-indigo-200"
          >
            {b}
          </div>
        ))}
      </div>

      {/* Model Comparison Bar Chart */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <h2 className="text-sm font-semibold text-slate-100">
          Baseline Evaluation — PUBLIC DATASET (Zenodo 7791532)
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Pipeline verification metrics only — not real-world fall detection accuracy.
        </p>

        {modelRows.length === 0 ? (
          <p className="mt-4 text-xs text-slate-500">No evaluation metrics available.</p>
        ) : (
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelRows} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid stroke="#1E2E47" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" stroke="#94A3B8" tick={{ fontSize: 12 }} />
                <YAxis domain={[0, 1]} stroke="#94A3B8" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0C1524',
                    borderColor: '#1E2E47',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="macro_f1" name="Macro F1" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                <Bar dataKey="balanced_acc" name="Balanced Acc" fill="#818CF8" radius={[6, 6, 0, 0]} />
                <Bar dataKey="accepted_acc" name="Accepted Acc" fill="#10B981" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {modelRows.length > 0 && (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Macro F1</th>
                  <th className="py-2 pr-3">Balanced Acc</th>
                  <th className="py-2 pr-3">Rejection Rate</th>
                  <th className="py-2 pr-3">Accepted Acc</th>
                  <th className="py-2 pr-3">Latency (ms)</th>
                  <th className="py-2">Fall Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {modelRows.map((r) => (
                  <tr key={r.name} className="font-mono text-[11px] text-slate-300">
                    <td className="py-2 pr-3 font-semibold text-cyan-300">{r.name}</td>
                    <td className="py-2 pr-3">{r.macro_f1}</td>
                    <td className="py-2 pr-3">{r.balanced_acc}</td>
                    <td className="py-2 pr-3">{r.rejection_rate}</td>
                    <td className="py-2 pr-3">{r.accepted_acc}</td>
                    <td className="py-2 pr-3">{r.latency_ms}</td>
                    <td className="py-2 text-amber-300">{r.fall_status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Recorded activity distribution */}
      <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <h3 className="text-sm font-semibold text-slate-100">Recorded Predictions Distribution</h3>
        {data.activity_distribution.length === 0 ? (
          <p className="mt-2 text-xs text-slate-500">No prediction records stored in SQLite yet.</p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                  {Object.keys(data.activity_distribution[0]).map((k) => (
                    <th key={k} className="py-2 pr-3">
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E2E47]/60">
                {data.activity_distribution.map((row, idx) => (
                  <tr key={idx} className="font-mono text-[11px] text-slate-300">
                    {Object.values(row).map((v, vi) => (
                      <td key={vi} className="py-2 pr-3">
                        {String(v)}
                      </td>
                    ))}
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
