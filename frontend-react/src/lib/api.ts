import type {
  AlertsResponse,
  AnalyticsResponse,
  AuditLogRecord,
  DataSourceType,
  DatasetPreviewResponse,
  DatasetsResponse,
  LiveLatestResponse,
  LiveSnapshot,
  LoginResponse,
  ModelsResponse,
  OverviewResponse,
  SettingsResponse,
  UserRole,
} from '../types/api'

const RAW_API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.trim()
const API_BASE = RAW_API_BASE ? RAW_API_BASE.replace(/\/+$/, '') : '/api'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  token?: string | null,
): Promise<T> {
  const headers = new Headers(options.headers)
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  })

  if (!res.ok) {
    let detail = res.statusText || `HTTP ${res.status}`
    try {
      const json = (await res.json()) as { detail?: string }
      if (json.detail) detail = json.detail
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(res.status, detail)
  }

  return (await res.json()) as T
}

export const api = {
  health: () => request<{ status: string }>('/health'),

  login: (username: string, password: string) =>
    request<LoginResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }),

  overview: (token: string) => request<OverviewResponse>('/overview', {}, token),

  liveLatest: (token: string) => request<LiveLatestResponse>('/live/latest', {}, token),

  triggerSimulatedReplay: (token: string, seed = 101, duration_seconds = 45) =>
    request<LiveSnapshot>(
      '/pipeline/replay',
      {
        method: 'POST',
        body: JSON.stringify({ mode: 'simulated_demo', seed, duration_seconds }),
      },
      token,
    ),

  triggerFileReplay: (
    token: string,
    file_path: string,
    source_type: DataSourceType,
    max_frames?: number,
  ) =>
    request<LiveSnapshot>(
      '/pipeline/replay',
      {
        method: 'POST',
        body: JSON.stringify(
          max_frames != null
            ? { mode: 'file', file_path, source_type, max_frames }
            : { mode: 'file', file_path, source_type },
        ),
      },
      token,
    ),

  alerts: (token: string, limit = 200) =>
    request<AlertsResponse>(`/alerts?limit=${limit}`, {}, token),

  acknowledgeAlert: (token: string, alertId: string, note?: string) =>
    request<Record<string, unknown>>(
      `/alerts/${encodeURIComponent(alertId)}/acknowledge`,
      { method: 'POST', body: JSON.stringify({ note: note || null }) },
      token,
    ),

  reviewAlert: (
    token: string,
    alertId: string,
    review_status: 'not_reviewed' | 'confirmed' | 'false_alarm' | 'uncertain',
    notes?: string,
  ) =>
    request<Record<string, unknown>>(
      `/alerts/${encodeURIComponent(alertId)}/review`,
      { method: 'POST', body: JSON.stringify({ review_status, notes: notes || null }) },
      token,
    ),

  analytics: (token: string) => request<AnalyticsResponse>('/analytics', {}, token),

  datasets: (token: string) => request<DatasetsResponse>('/datasets', {}, token),

  previewDataset: (token: string, filePath: string, maxRows = 100) =>
    request<DatasetPreviewResponse>(
      `/datasets/preview?file_path=${encodeURIComponent(filePath)}&max_rows=${maxRows}`,
      {},
      token,
    ),

  uploadDataset: (token: string, file: File, source_type: DataSourceType) => {
    const form = new FormData()
    form.append('file', file)
    form.append('source_type', source_type)
    return request<{
      generated_filename: string
      path: string
      source_type: string
      size_bytes: number
      frames_validated: number
    }>('/datasets/upload', { method: 'POST', body: form }, token)
  },

  labelSession: (
    token: string,
    sessionId: string,
    payload: {
      start_time_utc: string
      end_time_utc: string
      activity_label: string
      notes?: string
    },
  ) =>
    request<{ status: string; session_id: string; activity_label: string }>(
      `/datasets/${encodeURIComponent(sessionId)}/label`,
      { method: 'POST', body: JSON.stringify(payload) },
      token,
    ),

  deleteParticipant: (token: string, participantId: string) =>
    request<Record<string, unknown>>(
      `/datasets/participants/${encodeURIComponent(participantId)}`,
      { method: 'DELETE' },
      token,
    ),

  models: (token: string) => request<ModelsResponse>('/models', {}, token),

  switchModel: (token: string, version: string) =>
    request<{
      active_version: string
      previous_version: string | null
      model_name: string
      honesty_label: string
      sha256_verified: boolean
    }>('/models/switch', { method: 'POST', body: JSON.stringify({ version }) }, token),

  rollbackModel: (token: string) =>
    request<{
      active_version: string
      rolled_back_from: string
      model_name: string
      honesty_label: string
      sha256_verified: boolean
    }>('/models/rollback', { method: 'POST' }, token),

  settings: (token: string) => request<SettingsResponse>('/settings', {}, token),

  updateSettings: (
    token: string,
    payload: {
      duplicate_suppression_seconds?: number
      min_peak_change_rate?: number
      cooldown_seconds?: number
      retention_days?: number
    },
  ) =>
    request<SettingsResponse>(
      '/settings',
      { method: 'POST', body: JSON.stringify(payload) },
      token,
    ),

  createUser: (token: string, username: string, password: string, role: UserRole) =>
    request<Record<string, unknown>>(
      '/users',
      { method: 'POST', body: JSON.stringify({ username, password, role }) },
      token,
    ),

  purgeRetention: (token: string, retention_days: number, dry_run: boolean) =>
    request<Record<string, unknown>>(
      '/retention/purge',
      { method: 'POST', body: JSON.stringify({ retention_days, dry_run }) },
      token,
    ),

  backupDatabase: (token: string) =>
    request<{ backup_path: string }>('/database/backup', { method: 'POST' }, token),

  logs: (token: string, limit = 100) =>
    request<{ logs: AuditLogRecord[] }>(`/logs?limit=${limit}`, {}, token),
}
