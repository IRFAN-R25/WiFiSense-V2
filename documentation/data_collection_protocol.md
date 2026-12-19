# Wi-FiSense Supervised Data Collection Protocol & Consent Template

> **Institutional / Ethics Notice:** Collecting human-activity data — even low-risk controlled demonstrations — may require ethics committee or institutional review board (IRB) approval at your university or organization. **Verify institutional requirements before recruiting any volunteer.**

---

## 1. Safety Rules (Mandatory)

1. **No real or dangerous falls.** Only controlled, low-risk demonstrations (e.g., slowly lowering onto a thick crash mat / padded mattress, or sitting down quickly onto a cushioned chair).
2. **Crash mat & clear floor:** Remove sharp corners, furniture edges, cables, and trip hazards within 2 meters of the mat.
3. **Spotter present:** At least one supervisor/spotter must be physically present in the room during all `fall_like` demonstrations.
4. **Right to stop:** Any adult volunteer may pause or stop participation at any time without explanation or penalty.
5. **No audio or video:** Only Wi-Fi CSI amplitudes/metadata are recorded.

---

## 2. Target Hardware Setup (2 × ESP32-S3-DevKitC-1)

1. Flash Board 1 (`csi_send`) and Board 2 (`csi_recv`) per [esp32_s3_esp_csi_setup.md](esp32_s3_esp_csi_setup.md).
2. **Fixed 2.4 GHz channel:** Lock **both** boards to the exact same channel (e.g., Channel `6`) and keep it fixed across every session in the study.
3. **Baud rate:** Receiver UART must be `>= 921600` baud; verify sustained Hz and packet loss with `python scripts/check_hardware.py --port COMx` before collecting data.
4. **Device placement:** Place Transmitter and Receiver `2.0–4.0 m` apart at waist/chest height (`~0.8–1.2 m`), spanning the activity zone. Do not move cables or boards mid-session unless testing a deliberate placement-shift condition.

### Placement Log Template
Record one row per session (and enforce via `scripts/create_recording_session.py`):
* `session_id`: e.g. `20261220_roomA_P001_s01`
* `participant_id` (pseudonymous only): `P001`, `P002`, `P003`...
* `environment_id`: `room_a` (living room), `room_b` (bedroom/office)
* `receiver_placement`: e.g. `north_desk_1.0m_height_3.2m_LOS`
* `channel_24ghz`: `6`
* `tx_rate_target_hz`: `100`
* `notes`: furniture layout, presence of other people/pets

---

## 3. Session Structure, Activities & Repetitions

Aim for **>= 3 adult volunteers** across **>= 2 rooms** (`~10–15 minutes` per participant per room). Include confusing everyday movements so false alarms are honestly measured:

| Activity Label | Demonstration Instructions | Recommended Repetitions / Duration |
| --- | --- | --- |
| `walking` | Normal indoor walking across the TX-RX path | 3 × 20–30 s bouts |
| `standing` | Quiet standing / minor sway in path | 3 × 15–20 s bouts |
| `sitting` | Normal sitting AND **sitting down fast** onto cushioned chair | 5 normal + 5 fast reps |
| `lying_down` | Controlled lying down onto crash mat | 5 slow reps (stay still 5 s after) |
| `other_normal` | **Confusing activities:** bending to tie shoes, picking up an object, dropping a book/bottle onto floor, another person walking nearby | 3–5 reps each |
| `fall_like` | Controlled low-risk lowering/collapsing onto thick crash mat with spotter, followed by 5–10 s stillness | 5–8 controlled reps per room |

### Timestamped Labelling Procedure
1. Create a session folder and metadata manifest using:
   ```powershell
   python scripts/create_recording_session.py --session-id s_p001_roomA_01 --participant P001 --environment room_a --placement "desk_1m_3m_LOS" --label walking
   ```
2. Record start/end UTC timestamps (or use a synced stopwatch/marker script) for each activity bout, and store intervals in `labels`.
3. Every recording must pass `scripts/create_recording_session.py --validate-only <manifest.json>` (verifying `participant_id`, `environment_id`, `receiver_placement`, and `activity_label` are non-empty) before training.
4. Load validated `.jsonl`/`.csv` recordings into the dashboard via the **Dataset** page (`Upload Safe CSV / JSONL Recording` -> tag **`REAL`**).

---

## 4. Participant Information Sheet & Consent Form Template

### Participant Information Sheet (Template)
* **Project:** Wi-FiSense — Privacy-Preserving Indoor Activity & Suspected-Fall Sensing Research Prototype.
* **What is recorded:** Radio-frequency Wi-Fi Channel State Information (CSI) packet amplitudes between two small ESP32-S3 boards, labelled only with a pseudonymous ID (e.g., `P001`), room ID, placement note, and activity label. **No cameras, microphones, or personal names are recorded.**
* **What you will be asked to do:** Perform normal everyday movements (walking, sitting, standing, bending, picking up objects) and safe, low-risk controlled demonstrations onto a thick crash mat with a spotter present.
* **Voluntary participation & withdrawal:** Participation is completely voluntary. You may pause or withdraw at any time without giving a reason, and you may request deletion of all recordings linked to your pseudonymous ID at any time (`DELETE /datasets/participants/<ID>`).
* **Data storage & retention:** Stored locally on an access-controlled research laptop in SQLite/JSONL files; retained for up to `30` days (configurable) unless extended for active research analysis.

### Consent Form (Template)
> I confirm that I am an adult (18+) volunteer, I have read and understood the Participant Information Sheet, I have had the opportunity to ask questions, and I understand that:
> 1. No video or audio is recorded; my data is stored under a pseudonymous ID (`______`).
> 2. I will only perform safe, supervised demonstrations and may stop at any time.
> 3. I can request deletion of my recorded sessions at any time.
> 4. Wi-FiSense is a research prototype, not a medical or emergency device.
>
> Pseudonymous Participant ID: `__________` | Date (UTC): `__________` | Signature (stored offline in physical/locked research log, never in the database): `____________________`
