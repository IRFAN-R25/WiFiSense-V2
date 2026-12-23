import React, { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { AuthUser } from '../types/api'

interface AuthState {
  token: string | null
  user: AuthUser | null
  expiresAt: number | null
  isAuthenticated: boolean
  backendOnline: boolean | null
  login: (username: string, password: string) => Promise<void>
  logout: () => void
  checkHealth: () => Promise<boolean>
}

const STORAGE_KEY = 'wifisense_v2_session'

const AuthContext = createContext<AuthState | null>(null)

function loadSession(): { token: string; user: AuthUser; expiresAt: number } | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as { token: string; user: AuthUser; expiresAt: number }
    if (!parsed.token || !parsed.user || !parsed.expiresAt) return null
    if (parsed.expiresAt * 1000 <= Date.now()) {
      sessionStorage.removeItem(STORAGE_KEY)
      return null
    }
    return parsed
  } catch {
    return null
  }
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const initial = loadSession()
  const [token, setToken] = useState<string | null>(initial?.token ?? null)
  const [user, setUser] = useState<AuthUser | null>(initial?.user ?? null)
  const [expiresAt, setExpiresAt] = useState<number | null>(initial?.expiresAt ?? null)
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null)

  const checkHealth = useCallback(async () => {
    try {
      await api.health()
      setBackendOnline(true)
      return true
    } catch {
      setBackendOnline(false)
      return false
    }
  }, [])

  useEffect(() => {
    void checkHealth()
    const timer = window.setInterval(() => {
      void checkHealth()
    }, 15000)
    return () => window.clearInterval(timer)
  }, [checkHealth])

  const login = useCallback(async (username: string, password: string) => {
    const res = await api.login(username.trim(), password)
    sessionStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ token: res.access_token, user: res.user, expiresAt: res.expires_at }),
    )
    setToken(res.access_token)
    setUser(res.user)
    setExpiresAt(res.expires_at)
    setBackendOnline(true)
  }, [])

  const logout = useCallback(() => {
    sessionStorage.removeItem(STORAGE_KEY)
    setToken(null)
    setUser(null)
    setExpiresAt(null)
  }, [])

  return (
    <AuthContext.Provider
      value={{
        token,
        user,
        expiresAt,
        isAuthenticated: Boolean(token && user),
        backendOnline,
        login,
        logout,
        checkHealth,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
