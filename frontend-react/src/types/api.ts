export type UserRole = 'admin' | 'reviewer' | 'viewer'

export type DataSourceType = 'REAL' | 'PUBLIC DATASET' | 'SIMULATED'

export interface AuthUser {
  id: number
  username: string
  role: UserRole
}

export interface LoginResponse {
  authenticated: boolean
  access_token: string
  token_type: string
  expires_at: number
  user: AuthUser
}

export interface AlertStats {
  total_alerts: number
  real_alerts: number
  real_false_alarms: number
  replay_alerts: number
  replay_false_alarms: number
  unreviewed_alerts: number
}

export interface AlertRecord {
  alert_id: string
  session_id: string | null
  created_at_utc: string
  alert_text: string
  predicted_activity: string
  confidence_score: number
  confidence_category: string
  signal_quality: number
  verification_evidence_json?: string
  verification_evidence?: Record<string, unknown>
  source_type: DataSourceType
  is_replay: boolean | number
  model_version: string
  stage1_rule: string
  acknowledged: boolean | number
  acknowledged_at_utc: string | null
  acknowledged_by: string | null
  review_status: 'not_reviewed' | 'confirmed' | 'false_alarm' | 'uncertain'
  external_notification_status: string
}

export interface OverviewResponse {
  system_status: string
  mode: string
  disclaimer: string
  receiver: {
    board: string
    connected: boolean
    available_ports: string[]
    csi_available: boolean
    packet_rate_status: string
    subcarrier_status: string
    phase_available: boolean
    aoa_supported: boolean
    [key: string]: unknown
  }
  active_model: {
    version: string
    model_name: string
    classes: string[]
    honesty_label: string
  }
  stage1_rule: 'signal_only' | 'classifier_assisted'
  stage1_rule_note: string
  current_activity: string
  latest_event: AlertRecord | null
  alert_stats: AlertStats
}

export interface WindowDecision {
  window_id: string
  timestamp_utc: string
  predicted_activity: string
  confidence_score: number
  confidence_category: string
  signal_quality: number
  verification_status: string
  final_decision: string
  reason_code?: string
  [key: string]: unknown
}

export interface ActivityTimelineEntry {
  window_id: string
  timestamp_utc: string
  elapsed_s: number
  state: string
  display_label: string
  source_mode: 'classifier_assisted' | 'signal_only'
  mean_abs_diff: number
  quality_score: number
  confidence_score: number
  is_suspected_fall: boolean
  is_post_fall: boolean
}

export interface PostFallStatus {
  has_suspected_fall: boolean
  status:
    | 'none'
    | 'inactivity_after_event'
    | 'movement_resumed_after_event'
    | 'insufficient_post_fall_data'
  alert_priority?: 'none' | 'standard' | 'high_priority' | 'uncertain'
  escalated_due_to_prolonged_inactivity?: boolean
  prolonged_inactivity_threshold_s?: number
  max_contiguous_inactivity_s?: number
  recommended_action?: string
  suspected_fall_at_utc: string | null
  suspected_fall_elapsed_s: number | null
  resumed_at_utc: string | null
  resumed_elapsed_s: number | null
  inactivity_duration_s: number
  post_fall_windows: number
  post_fall_movement_windows: number
  post_fall_inactivity_windows: number
  post_fall_unknown_windows?: number
  post_fall_transient_windows?: number
  alert_preserved: boolean
  note: string
}

export interface LiveSnapshot {
  session_id: string
  source_type: DataSourceType
  source_name: string
  is_replay: boolean
  frames_total?: number
  truncated?: boolean
  model_version: string
  model_label: string
  classifier_note: string
  active_stage1_rule: 'signal_only' | 'classifier_assisted'
  stage1_rule_note: string
  confidence_disclaimer: string
  timestamps_s: number[]
  raw_sub0: (number | null)[]
  proc_sub0: (number | null)[]
  decisions: WindowDecision[]
  alerts_raised: AlertRecord[]
  pending_resolved_at_end?: Record<string, unknown> | null
  activity_timeline?: ActivityTimelineEntry[]
  post_fall_status?: PostFallStatus | null
  extraction_ms_per_window: number
}

export interface LiveLatestResponse {
  status: string
  snapshot: LiveSnapshot | null
}

export interface AlertsResponse {
  stage1_rule: string
  stage1_rule_note: string
  stats: AlertStats
  alerts: AlertRecord[]
}

export interface DatasetFile {
  path: string
  name: string
  category: string
  size_bytes: number
  size_mb: number
  git_ignored: boolean
  exceeds_20mb_limit: boolean
  renderable_in_ui: boolean
}

export interface SessionItem {
  session_id: string
  source_type: DataSourceType
  source_name: string
  device_id: string
  participant_id: string | null
  environment_id: string | null
  frame_count: number
  validation_passed: number | boolean
  is_replay: number | boolean
  started_at_utc: string
  ended_at_utc: string | null
}

export interface DatasetsResponse {
  sessions: SessionItem[]
  files: DatasetFile[]
}

export interface DatasetPreviewResponse {
  path: string
  size_bytes: number
  source_type: string
  preview_count: number
  rows: Array<{
    timestamp_utc: string
    seq_id: number | null
    source_type: string
    activity_label: string | null
    subcarrier_count: number
    amp_mean: number | null
  }>
}

export interface ModelVersionRecord {
  version: string
  model_name: string
  source_types_json: string
  label_tag: string
  bundle_path: string
  manifest_sha256: string
  previous_model_version: string | null
  is_active: number | boolean
  registered_at_utc: string
}

export interface ModelsResponse {
  active_version: string
  previous_version: string | null
  honesty_label: string
  models: ModelVersionRecord[]
}

export interface AnalyticsResponse {
  banners: string[]
  phase4_evaluation: {
    selected_model?: string
    models?: Record<
      string,
      {
        source_types: string[]
        macro_f1_raw_top_class: number
        balanced_accuracy_raw_top_class: number
        accuracy_raw_top_class?: number
        rejection_rate: number
        accepted_accuracy: number
        latency_mean_ms: number
        latency_p95_ms?: number
        model_size_bytes?: number
        fall_detection_status: string
      }
    >
  } | null
  phase5_ablation: {
    pending_statement?: string
    simulated_results?: Array<Record<string, unknown>>
    public_dataset_replay_results?: Array<Record<string, unknown>>
  } | null
  activity_distribution: Array<Record<string, unknown>>
  alert_stats: AlertStats
}

export interface SettingsResponse {
  hardware: Record<string, unknown>
  preprocessing: Record<string, unknown>
  verification: {
    stage1: { min_peak_change_rate: number; [key: string]: unknown }
    stage2: { cooldown_seconds: number; follow_window_count: number; [key: string]: unknown }
    decision: Record<string, unknown>
  }
  alerts: {
    alert_text: string
    duplicate_suppression_seconds: number
    external_notifications_enabled: boolean
  }
  retention_days: number
  users?: Array<{
    id: number
    username: string
    role: UserRole
    is_active: number
    created_at_utc: string
  }>
}

export interface AuditLogRecord {
  id: number
  timestamp_utc: string
  level: string
  actor: string
  action: string
  target: string | null
  details_json: string
}
