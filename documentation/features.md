# Wi-FiSense Feature Reference (`documentation/features.md`)

> **Important Principle:** **No single feature identifies a fall.**
> Fall-like events must be inferred from combinations of amplitude dynamics, spectral shifts, subcarrier structure, and multi-window temporal verification (Stage 1 + Stage 2), and every detection remains a *"suspected fall requiring human check"*.
>
> **Phase Features Status:** **PENDING** (disabled via `phase_features_enabled: false` until ESP32-S3 phase stability is empirically verified on real hardware).

All features below are computed strictly over **valid samples** (`valid_mask=True`) within each sliding window `[T_valid, C]`, where $T_v$ is the number of valid time steps, $C$ is the number of kept subcarriers, $x_{t,c}$ is the preprocessed amplitude, and $\bar{x}_t = \frac{1}{C}\sum_{c=1}^C x_{t,c}$ is the subcarrier-mean temporal envelope.

---

## 1. Amplitude & Time-Domain Statistics

| Feature | Formula | Why It May Help | Known Weakness |
| --- | --- | --- | --- |
| `amp_mean` | $\mu = \frac{1}{T_v C}\sum_{t,c} x_{t,c}$ | Captures overall signal level shift caused by body posture/obstruction. | Sensitive to room layout, Tx/Rx distance, and baseline drift if unnormalized. |
| `amp_std` | $\sigma = \sqrt{\frac{1}{T_v C}\sum_{t,c} (x_{t,c} - \mu)^2}$ | Measures overall amplitude spread; higher during active movement than stillness. | Cannot separate a slow walk from a fast transient by itself. |
| `amp_var` | $\sigma^2$ | Amplifies large amplitude excursions typical of torso motion. | Strongly affected by unremoved impulse outliers. |
| `amp_min` | $\min_{t,c} x_{t,c}$ | Captures deep multipath fades during body obstruction. | Single-sample minimum is sensitive to localized noise dips. |
| `amp_max` | $\max_{t,c} x_{t,c}$ | Captures peak constructive reflection spikes. | Cannot distinguish a fall spike from dropping an object or sitting fast. |
| `amp_range` | $\text{amp\_max} - \text{amp\_min}$ | Summarizes total peak-to-peak dynamic excursion in the window. | Sensitive to single extreme values; ignores duration. |
| `amp_skewness` | $\frac{1}{T_v C}\sum_{t,c} \left(\frac{x_{t,c}-\mu}{\sigma}\right)^3$ | Detects asymmetric bursts (e.g., brief spike above a quiet baseline). | Unstable when variance is very small or sample count is low. |
| `amp_kurtosis` | $\frac{1}{T_v C}\sum_{t,c} \left(\frac{x_{t,c}-\mu}{\sigma}\right)^4 - 3$ | Excess kurtosis highlights heavy-tailed transients like sudden impacts. | Sitting down quickly or bumping furniture can also produce high kurtosis. |
| `signal_energy` | $\frac{1}{T_v C}\sum_{t,c} x_{t,c}^2$ | Reflects total signal power across the window. | Depends heavily on static baseline offset when normalization is off. |
| `mean_abs_diff` | $\frac{1}{(T_v-1)C}\sum_{t=1}^{T_v-1}\sum_c \|x_{t+1,c} - x_{t,c}\|$ | Quantifies average instantaneous rate of change across subcarriers. | Continuous vigorous walking can match a brief fall's average rate. |
| `zero_crossing_count` | Count of sign flips in $(\bar{x}_t - \bar{\mu})$ | Estimates oscillation/stride cadence (e.g., periodic walking vs single step). | Sensitive to low-frequency drift around the mean. |
| `peak_count` | Count of local maxima in $\bar{x}_t > \bar{\mu} + k\sigma_{\bar{x}}$ | Separates repetitive multi-peak activities (walking) from single-event transients. | Threshold $k$ can miss smaller secondary peaks during complex falls. |
| `movement_duration_s` | $\frac{1}{f_s}\sum_t \mathbb{1}\left(\|\bar{x}_t - \text{med}(\bar{x})\| > \tau \cdot s\right)$ | Measures how long motion persists inside the window (falls are brief vs walking). | Depends on baseline scale estimate $s$ inside short windows. |
| `movement_duration_ratio` | $\text{movement\_duration\_s} / (T_v / f_s)$ | Window-length-normalized fraction of active samples. | Short windows with edge-aligned events may undercount duration. |

---

## 2. Frequency-Domain Features

Computed via Hann-windowed `rfft` on mean-centered subcarrier columns, averaged across subcarriers into power spectral density $P(f)$.

| Feature | Formula | Why It May Help | Known Weakness |
| --- | --- | --- | --- |
| `spec_energy_0_2hz` | $\sum_{0 \le f < 2} P(f)$ | Captures slow posture transitions (standing, sitting, bending, lying down). | Easily contaminated by slow environmental drift or door motion. |
| `spec_energy_2_5hz` | $\sum_{2 \le f < 5} P(f)$ | Captures typical indoor walking cadence and moderate limb motion. | Overlaps with rapid sitting or energetic arm movement. |
| `spec_energy_5_10hz` | $\sum_{5 \le f < 10} P(f)$ | Captures higher-speed torso descent and sudden fall transients. | Can also appear during running, jumping, or pet movement. |
| `spec_energy_10_20hz` | $\sum_{10 \le f < 20} P(f)$ | Captures sharp broadband bursts immediately around impact/drop. | Vulnerable to RF packet jitter and high-frequency electronics noise. |
| `dominant_freq_hz` | $\arg\max_{f > 0} P(f)$ | Identifies primary periodicity (e.g., walking stride frequency vs non-periodic). | Undefined/noisy for non-periodic single impulses or near-static windows. |
| `spectral_entropy` | $-\frac{\sum p_f \log_2 p_f}{\log_2 N_f},\; p_f = \frac{P(f)}{\sum P}$ | Broadband impulses (fall-like) spread energy across frequencies, raising entropy. | White noise also has high spectral entropy — must pair with energy/quality. |

---

## 3. Subcarrier-Level & Spatial-Diversity Features

| Feature | Formula | Why It May Help | Known Weakness |
| --- | --- | --- | --- |
| `subcarrier_std_across_channels` | $\frac{1}{T_v}\sum_t \text{std}_c(x_{t,c})$ | Measures frequency-selective multipath spread across OFDM subcarriers. | Sensitive to static room geometry and furniture layout across rooms. |
| `subcarrier_cv_across_channels` | $\frac{1}{T_v}\sum_t \frac{\text{std}_c(x_{t,c})}{\|\bar{x}_t\| + \epsilon}$ | Scale-normalized cross-subcarrier dispersion (inspired by TCS-Fall). | Can inflate near deep fading nulls when $\|\bar{x}_t\|$ is small. |
| `mean_pairwise_subcarrier_corr` | $\frac{2}{C(C-1)}\sum_{i<j}\text{corr}(x_{\cdot,i}, x_{\cdot,j})$ | Whole-body motion drives coherent shifts across adjacent subcarriers; noise is uncorrelated. | Static windows with zero variance yield `0.0`, mimicking uncorrelated noise. |
| `pca_evr_1` .. `pca_evr_3` | $\lambda_k / \sum_j \lambda_j$ from SVD of centered $X$ | Captures how cleanly subcarrier variance concentrates into 1–3 coherent motion modes. | Principal directions rotate across rooms/placements; EVRs help more than raw loadings. |

---

## 4. Fall-Relevant Temporal Features (Stage 2 Verification Support)

Computed on instantaneous envelope change rate $d_t = \|\bar{x}_{t+1} - \bar{x}_t\| \cdot f_s$, centered around the peak index $t^* = \arg\max_t d_t$.

| Feature | Formula | Why It May Help | Known Weakness |
| --- | --- | --- | --- |
| `peak_change_rate` | $\max_t d_t$ | Captures peak velocity/intensity of the sharpest transition in the window. | Fast sitting or dropping a heavy object can produce similar single spikes. |
| `pre_peak_activity` | $\sqrt{\text{mean}_{t < t^*}(d_t^2)}$ | Quantifies motion level leading up to the peak event (e.g., walking before a slip). | Small if the peak occurs near the very start of the window (`peak_time_fraction` near 0). |
| `post_peak_activity` | $\sqrt{\text{mean}_{t > t^*}(d_t^2)}$ | Quantifies residual motion after the peak (often low after a fall). | Small if the peak occurs near the window's right edge; multi-window Stage 2 resolves this. |
| `post_to_pre_activity_ratio` | $\frac{\text{post\_peak\_activity} + \epsilon}{\text{pre\_peak\_activity} + \epsilon}$ | Low ratio (< 1) indicates sudden transient followed by stillness/reduced motion. | Ambiguous if another person/pet enters immediately after the event. |
| `peak_to_post_energy_ratio` | $\frac{(\text{peak\_change\_rate})^2 + \epsilon}{(\text{post\_peak\_activity})^2 + \epsilon}$ | High ratio highlights a sharp spike followed by quiet recovery. | Can be triggered by a sudden clap or object drop onto a quiet floor. |
| `peak_time_fraction` | $t^* / \max(1, T_v - 2)$ | Indicates where inside the window the peak occurred (`0` = start, `1` = end). | Boundary peaks limit how much post-peak context exists inside a single window. |
