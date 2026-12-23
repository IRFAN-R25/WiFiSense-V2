import React, { useState } from 'react'
import { motion } from 'framer-motion'
import { Eye, EyeOff, Lock, ShieldCheck, User, Wifi, AlertCircle, Loader2 } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { ApiError } from '../lib/api'

export function LoginPage() {
  const { login, backendOnline } = useAuth()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [showPw, setShowPw] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    if (!username.trim() || !password) {
      setError('Please enter both username and password.')
      return
    }
    setLoading(true)
    try {
      await login(username, password)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message)
      } else {
        setError('Unable to reach the WiFiSense backend API. Ensure FastAPI is running on port 8000.')
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-[#080F1C] px-4 py-10">
      {/* Subtle ambient grid */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.07]"
        style={{
          backgroundImage:
            'linear-gradient(to right, #22D3EE 1px, transparent 1px), linear-gradient(to bottom, #22D3EE 1px, transparent 1px)',
          backgroundSize: '48px 48px',
        }}
      />

      <div className="relative z-10 grid w-full max-w-5xl grid-cols-1 overflow-hidden rounded-3xl border border-[#1E2E47] bg-[#111C2E]/90 shadow-2xl shadow-black/50 backdrop-blur lg:grid-cols-12">
        {/* Left: Wi-Fi Sensing Visualization */}
        <div className="relative hidden flex-col justify-between border-r border-[#1E2E47] bg-[#0B1424] p-10 lg:col-span-6 lg:flex">
          <div>
            <div className="inline-flex items-center gap-2.5 rounded-full border border-cyan-400/30 bg-cyan-500/10 px-3.5 py-1.5 text-xs font-medium text-cyan-300">
              <Wifi className="h-3.5 w-3.5" />
              Privacy-Preserving CSI Research Platform
            </div>
            <h1 className="mt-6 text-3xl font-bold tracking-tight text-slate-50">
              WiFiSense <span className="text-cyan-400">V2</span>
            </h1>
            <p className="mt-3 max-w-sm text-sm leading-relaxed text-slate-400">
              Monitor indoor Wi-Fi Channel State Information amplitudes, two-stage temporal
              verification, and SHA-256 verified models — without cameras, microphones, or wearables.
            </p>
          </div>

          {/* Animated RF wave SVG */}
          <div className="my-8 flex items-center justify-center">
            <svg viewBox="0 0 360 180" className="h-44 w-full max-w-sm" aria-hidden="true">
              <defs>
                <linearGradient id="waveCyan" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#22D3EE" stopOpacity="0.1" />
                  <stop offset="50%" stopColor="#22D3EE" stopOpacity="0.9" />
                  <stop offset="100%" stopColor="#818CF8" stopOpacity="0.15" />
                </linearGradient>
                <linearGradient id="waveIndigo" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#818CF8" stopOpacity="0.08" />
                  <stop offset="50%" stopColor="#818CF8" stopOpacity="0.7" />
                  <stop offset="100%" stopColor="#22D3EE" stopOpacity="0.1" />
                </linearGradient>
              </defs>

              {[0, 1, 2].map((ring) => (
                <motion.circle
                  key={ring}
                  cx="56"
                  cy="90"
                  r={22 + ring * 26}
                  fill="none"
                  stroke="#22D3EE"
                  strokeOpacity="0.35"
                  strokeWidth="1.2"
                  animate={{ r: [22 + ring * 20, 44 + ring * 24, 22 + ring * 20], opacity: [0.5, 0.12, 0.5] }}
                  transition={{ duration: 3.4, repeat: Infinity, delay: ring * 0.55, ease: 'easeInOut' }}
                />
              ))}

              <motion.path
                d="M 56 90 Q 115 30, 180 90 T 304 90"
                fill="none"
                stroke="url(#waveCyan)"
                strokeWidth="2.4"
                animate={{
                  d: [
                    'M 56 90 Q 115 28, 180 90 T 304 90',
                    'M 56 90 Q 115 150, 180 90 T 304 90',
                    'M 56 90 Q 115 28, 180 90 T 304 90',
                  ],
                }}
                transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
              />
              <motion.path
                d="M 56 90 Q 130 130, 180 90 T 304 90"
                fill="none"
                stroke="url(#waveIndigo)"
                strokeWidth="1.8"
                strokeDasharray="6 6"
                animate={{
                  d: [
                    'M 56 90 Q 130 135, 180 90 T 304 90',
                    'M 56 90 Q 130 45, 180 90 T 304 90',
                    'M 56 90 Q 130 135, 180 90 T 304 90',
                  ],
                }}
                transition={{ duration: 3.6, repeat: Infinity, ease: 'easeInOut' }}
              />

              <circle cx="56" cy="90" r="8" fill="#22D3EE" />
              <text x="42" y="118" fill="#94A3B8" fontSize="10" fontFamily="JetBrains Mono, monospace">
                TX
              </text>
              <circle cx="304" cy="90" r="8" fill="#818CF8" />
              <text x="292" y="118" fill="#94A3B8" fontSize="10" fontFamily="JetBrains Mono, monospace">
                RX
              </text>
            </svg>
          </div>

          <div className="space-y-2 border-t border-[#1E2E47] pt-5 text-xs text-slate-400">
            <div className="flex items-center gap-2 text-slate-300">
              <ShieldCheck className="h-4 w-4 text-emerald-400" />
              Argon2id authentication · HMAC-SHA256 tokens · Strict RBAC
            </div>
            <p>
              Research prototype only — not a medical or emergency device. Real ESP32-S3 hardware
              validation remains <span className="font-mono text-amber-300">PENDING</span>.
            </p>
          </div>
        </div>

        {/* Right: Sign-In Form */}
        <div className="flex flex-col justify-center p-8 sm:p-10 lg:col-span-6">
          <div className="mb-6 flex items-center justify-between">
            <div className="flex items-center gap-2.5 lg:hidden">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/15 text-cyan-300">
                <Wifi className="h-5 w-5" />
              </div>
              <span className="text-lg font-bold text-slate-100">
                WiFiSense <span className="text-cyan-400">V2</span>
              </span>
            </div>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${
                backendOnline === true
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : backendOnline === false
                    ? 'border-red-500/40 bg-red-500/10 text-red-300'
                    : 'border-slate-600/50 bg-slate-700/20 text-slate-400'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendOnline === true
                    ? 'bg-emerald-400'
                    : backendOnline === false
                      ? 'bg-red-400'
                      : 'bg-slate-400'
                }`}
              />
              {backendOnline === true
                ? 'API Online'
                : backendOnline === false
                  ? 'API Offline'
                  : 'Checking API'}
            </span>
          </div>

          <h2 className="text-2xl font-semibold tracking-tight text-slate-50">Sign In</h2>
          <p className="mt-1.5 text-sm text-slate-400">
            Authenticate with your local WiFiSense FastAPI account.
          </p>

          <form onSubmit={handleSubmit} className="mt-7 space-y-5" noValidate>
            <div>
              <label htmlFor="username" className="mb-1.5 block text-xs font-medium text-slate-300">
                Username
              </label>
              <div className="relative">
                <User className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="username"
                  type="text"
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="Enter username"
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] py-2.5 pr-4 pl-10 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-cyan-400/70 focus:ring-2 focus:ring-cyan-500/20"
                />
              </div>
            </div>

            <div>
              <label htmlFor="password" className="mb-1.5 block text-xs font-medium text-slate-300">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="password"
                  type={showPw ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter password"
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] py-2.5 pr-11 pl-10 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-cyan-400/70 focus:ring-2 focus:ring-cyan-500/20"
                />
                <button
                  type="button"
                  onClick={() => setShowPw((v) => !v)}
                  aria-label={showPw ? 'Hide password' : 'Show password'}
                  className="absolute top-1/2 right-3 -translate-y-1/2 text-slate-500 transition hover:text-slate-300"
                >
                  {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-200"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-500 px-4 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/15 transition hover:from-cyan-400 hover:to-indigo-400 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Authenticating...
                </>
              ) : (
                'Sign In to Dashboard'
              )}
            </button>
          </form>

          <p className="mt-6 text-center text-[11px] text-slate-500">
            Local single-machine research prototype · No credentials are hardcoded in the client.
          </p>
        </div>
      </div>
    </div>
  )
}
