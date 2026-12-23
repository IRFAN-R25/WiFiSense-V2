import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { LiveSnapshot } from '../types/api'

export function SignalChart({
  snapshot,
  height = 320,
}: {
  snapshot: LiveSnapshot | null
  height?: number
}) {
  if (!snapshot || snapshot.timestamps_s.length === 0) {
    return (
      <div
        style={{ height }}
        className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#1E2E47] bg-[#0B1424] text-center"
      >
        <p className="text-sm font-medium text-slate-300">No CSI signal samples loaded yet</p>
        <p className="mt-1 max-w-sm text-xs text-slate-500">
          Run a simulated replay or select a saved dataset file on the Live Monitoring page to
          visualize raw vs. processed subcarrier #0 amplitudes.
        </p>
      </div>
    )
  }

  const data = snapshot.timestamps_s.map((t, i) => ({
    t,
    raw: snapshot.raw_sub0[i] ?? null,
    processed: snapshot.proc_sub0[i] ?? null,
  }))

  return (
    <div style={{ width: '100%', height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
          <CartesianGrid stroke="#1E2E47" strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="t"
            stroke="#64748B"
            tick={{ fontSize: 11, fill: '#94A3B8' }}
            tickFormatter={(v) => `${Number(v).toFixed(0)}s`}
          />
          <YAxis stroke="#64748B" tick={{ fontSize: 11, fill: '#94A3B8' }} width={46} />
          <Tooltip
            contentStyle={{
              backgroundColor: '#0C1524',
              borderColor: '#1E2E47',
              borderRadius: '10px',
              fontSize: '12px',
              color: '#F1F5F9',
            }}
            labelFormatter={(v) => `Time: ${Number(v).toFixed(2)}s`}
          />
          <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '6px' }} />
          <Line
            type="monotone"
            dataKey="raw"
            name="Raw Subcarrier #0"
            stroke="#818CF8"
            strokeWidth={1.6}
            dot={false}
            isAnimationActive={false}
          />
          <Line
            type="monotone"
            dataKey="processed"
            name="Processed Subcarrier #0"
            stroke="#22D3EE"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
