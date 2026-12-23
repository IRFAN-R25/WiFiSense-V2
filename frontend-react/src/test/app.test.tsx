import { describe, expect, it, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { SourceBadge, RuleBadge } from '../components/Badges'
import { VerificationStateMachine } from '../components/VerificationStateMachine'
import { ActivityTimeline } from '../components/ActivityTimeline'
import { App } from '../App'
import type { LiveSnapshot } from '../types/api'

// Mock fetch so health check in AuthProvider resolves cleanly without real network
globalThis.fetch = vi.fn(() =>
  Promise.resolve({
    ok: true,
    json: () => Promise.resolve({ status: 'ok' }),
  } as Response),
)

describe('WiFiSense V2 React UI', () => {
  it('renders login page with password toggle and validation', async () => {
    render(<App />)
    expect(screen.getByRole('heading', { name: 'Sign In' })).toBeInTheDocument()

    const pwInput = screen.getByLabelText('Password') as HTMLInputElement
    expect(pwInput.type).toBe('password')

    fireEvent.click(screen.getByRole('button', { name: 'Show password' }))
    expect(pwInput.type).toBe('text')

    fireEvent.click(screen.getByRole('button', { name: 'Sign In to Dashboard' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Please enter both username and password.',
    )
  })

  it('distinguishes LIVE REAL from replayed REAL, PUBLIC DATASET, and SIMULATED', () => {
    const { rerender } = render(<SourceBadge sourceType="REAL" isReplay={false} />)
    expect(screen.getByText('LIVE REAL')).toBeInTheDocument()

    rerender(<SourceBadge sourceType="REAL" isReplay={true} />)
    expect(screen.getByText('REPLAY · REAL')).toBeInTheDocument()

    rerender(<SourceBadge sourceType="PUBLIC DATASET" isReplay={true} />)
    expect(screen.getByText('REPLAY · PUBLIC DATASET')).toBeInTheDocument()

    rerender(<SourceBadge sourceType="SIMULATED" isReplay={true} />)
    expect(screen.getByText('REPLAY · SIMULATED')).toBeInTheDocument()
  })

  it('renders RuleBadge for both detection modes', () => {
    const { rerender } = render(<RuleBadge rule="signal_only" />)
    expect(screen.getByText('signal_only')).toBeInTheDocument()

    rerender(<RuleBadge rule="classifier_assisted" />)
    expect(screen.getByText('classifier_assisted')).toBeInTheDocument()
  })

  it('displays exact suspected fall wording in VerificationStateMachine', () => {
    const { rerender } = render(<VerificationStateMachine snapshot={null} />)
    expect(screen.getAllByText('Normal / Idle Monitoring').length).toBeGreaterThan(0)

    const snap = {
      session_id: 's1',
      source_type: 'SIMULATED',
      source_name: 'sim',
      is_replay: true,
      model_version: 'none',
      model_label: 'test',
      classifier_note: 'test',
      active_stage1_rule: 'signal_only',
      stage1_rule_note: 'test',
      confidence_disclaimer: 'test',
      timestamps_s: [0, 1],
      raw_sub0: [1, 2],
      proc_sub0: [1, 2],
      decisions: [],
      alerts_raised: [
        {
          alert_id: 'alt_1',
          session_id: 's1',
          created_at_utc: '2026-01-01T00:00:00Z',
          alert_text: 'Suspected fall: human check required',
          predicted_activity: 'suspected_fall',
          confidence_score: 0,
          confidence_category: 'low',
          signal_quality: 0.95,
          source_type: 'SIMULATED',
          is_replay: true,
          model_version: 'none',
          stage1_rule: 'signal_only',
          acknowledged: false,
          acknowledged_at_utc: null,
          acknowledged_by: null,
          review_status: 'not_reviewed',
          external_notification_status: 'PENDING',
        },
      ],
      extraction_ms_per_window: 1,
    } as LiveSnapshot

    rerender(<VerificationStateMachine snapshot={snap} />)
    expect(screen.getAllByText('Suspected fall: human check required').length).toBeGreaterThan(0)
  })

  it('renders Post-Fall Movement Status and ActivityTimeline without clearing alert', () => {
    const snap = {
      session_id: 'pf_1',
      source_type: 'SIMULATED',
      source_name: 'sim',
      is_replay: true,
      frames_total: 4500,
      truncated: false,
      model_version: 'none',
      model_label: 'test',
      classifier_note: 'test',
      active_stage1_rule: 'signal_only',
      stage1_rule_note: 'test',
      confidence_disclaimer: 'test',
      timestamps_s: [0, 1, 2],
      raw_sub0: [1, 2, 1],
      proc_sub0: [1, 2, 1],
      decisions: [],
      alerts_raised: [],
      extraction_ms_per_window: 1,
      activity_timeline: [
        {
          window_id: 'w0',
          timestamp_utc: '2026-02-01T00:00:00Z',
          elapsed_s: 0.0,
          state: 'suspected_fall',
          display_label: 'Suspected fall: human check required',
          source_mode: 'signal_only',
          mean_abs_diff: 0.7,
          quality_score: 0.95,
          confidence_score: 0.0,
          is_suspected_fall: true,
          is_post_fall: false,
        },
        {
          window_id: 'w1',
          timestamp_utc: '2026-02-01T00:00:01Z',
          elapsed_s: 1.0,
          state: 'post_fall_inactivity',
          display_label: 'Post-fall inactivity',
          source_mode: 'signal_only',
          mean_abs_diff: 0.1,
          quality_score: 0.95,
          confidence_score: 0.0,
          is_suspected_fall: false,
          is_post_fall: true,
        },
        {
          window_id: 'w2',
          timestamp_utc: '2026-02-01T00:00:02Z',
          elapsed_s: 2.0,
          state: 'resumed_movement',
          display_label: 'Resumed movement',
          source_mode: 'signal_only',
          mean_abs_diff: 0.5,
          quality_score: 0.95,
          confidence_score: 0.0,
          is_suspected_fall: false,
          is_post_fall: true,
        },
      ],
      post_fall_status: {
        has_suspected_fall: true,
        status: 'movement_resumed_after_event',
        suspected_fall_at_utc: '2026-02-01T00:00:00Z',
        suspected_fall_elapsed_s: 0.0,
        resumed_at_utc: '2026-02-01T00:00:02Z',
        resumed_elapsed_s: 2.0,
        inactivity_duration_s: 0.5,
        post_fall_windows: 2,
        post_fall_movement_windows: 1,
        post_fall_inactivity_windows: 1,
        alert_preserved: true,
        note: 'Post-fall movement status is informational only. It does not clear existing alerts or indicate medical condition or recovery.',
      },
    } as LiveSnapshot

    render(<ActivityTimeline snapshot={snap} />)
    expect(screen.getByText('Movement resumed after event')).toBeInTheDocument()
    expect(screen.getByText(/Alert Preserved:/i)).toBeInTheDocument()
    expect(screen.getByText('4500 (full)')).toBeInTheDocument()
    expect(screen.getByText('Post-fall inactivity')).toBeInTheDocument()
    expect(screen.getByText('Resumed movement')).toBeInTheDocument()
  })
})
