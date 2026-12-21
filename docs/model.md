# Simulation and decision contract

## Geometry and time

All distances are metres and times are seconds. East is +x, north is +y. Headings and geometric bearings start at +x and increase counterclockwise. Configuration uses degrees for heading. Pose angles are radians. For vehicle position p and RSU r, range is ‖r − p‖ and bearing is atan2(r_y − p_y, r_x − p_x). The RSU is fixed. Speed in m/s is km/h divided by 3.6. Velocity is speed times (cos heading, sin heading).

Each segment specifies a decision count, constant tangential acceleration a and signed curvature κ in inverse metres. Over Δt, arc length is s = v Δt + a Δt²/2 and heading changes by δ = κs. The exact displacement is a chord of length s sin(δ/2)/(δ/2) along the midpoint heading, with the continuous straight-line limit s. Segment boundaries preserve speed and pose. Initial coordinate and speed jitter are independent uniform offsets within configured half-widths. Reverse motion is excluded.

A seeded Gymnasium reset draws a root seed for NumPy child streams covering mobility, cluster geometry and phases, shadowing, blockage, GPS, pilot measurements and data feedback. Unseeded resets advance Gymnasium's generator. The policy seed is separate. Call `action_space.seed` separately if using Gymnasium's own random action sampler.

## Channel

The transmitter is isotropic and emits a single stream. The receiver has N isotropic elements. An optional direct path and persistent clusters of single-bounce rays form a complex narrowband equivalent. Each cluster centre is uniform in a rectangle offset from the RSU by [−60, 60] m east and [−10, 45] m north. Rays have independent 1.5 m Gaussian offsets per coordinate and fixed random phase offsets. These distributions are experimental choices.

For path i with final source q_i, let e_i = (q_i − p)/‖q_i − p‖. The direct path uses q_i = r. A coincident receiver and source has undefined arrival direction and raises an error. With wavelength λ = 299792458/f in metres, f in Hz, and s_i the total length in metres,

```text
s_i       = ||r − q_i|| + ||q_i − p||
PL_i [dB] = 20 log10(4π / λ) + 10 n_i log10(max(s_i, 1))
L_i  [dB] = PL_i + reflection_i + shadow + sensitivity_i × blockage
P_i   [W] = 10^((tx_dBm − L_i − 30)/10)
α_i       = sqrt(P_i) exp(j (phase_offset_i − 2π s_i / λ))
f_D,i     = (e_i · velocity) / λ
```

The one-metre reference and exponent 2 recover [ITU-R P.525 free-space loss, equation 3](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.525-4-201908-S%21%21PDF-E.pdf#page=4) above one metre. The default non-line-of-sight exponent is 2.4. Reflected rays each add 6 dB plus 10 log10(total reflected ray count) to divide nominal reflected power among rays. LOS has zero reflection loss and phase offset. Positive Doppler indicates motion toward the source. The evolving propagation phase already includes it. See [Tse and Viswanath, chapter 2](https://web.stanford.edu/~dntse/wireless_book.html) for multipath, Doppler and fading background.

Shadowing is a common zero-mean Gaussian dB loss. It starts with standard deviation σ and evolves by X' = ρ X + σ sqrt(1 − ρ²) Z with standard normal innovation Z and ρ = exp(−displacement / correlation_m). Stationary geometry keeps the same complex channel unless an obstruction changes. For scheduled events the step interval is [start, start + steps). Random blockage starts with the configured probability on each step outside an ongoing random event and lasts duration_steps. Overlaps take the maximum dB loss. LOS sensitivity is 1, and reflected paths use reflected_fraction (0.1 by default). Loss clears abruptly. Contiguous blocked samples count as one event.

## Receive combining

The array axis remains parallel to global x even on curves. Its broadside angle θ is measured from +y toward +x in the folded field of view [−90°, 90°]. The direction cosine u = sin θ = e_x gives the ULA front/back ambiguity. Array spacing d is in wavelengths. The codebook uses B midpoint samples, avoiding duplicate endfire directions.

```text
a_n(u) = exp(j 2π n d u) / sqrt(N)       n = 0,...,N−1
u_b    = (2b + 1)/B − 1                  b = 0,...,B−1
w_b    = a(u_b)
h      = sqrt(N) Σ_i α_i a(e_i,x)
P_b    = |w_bᴴ h|²
SNR_b  = P_b / (k_B × 290 K × bandwidth_Hz × 10^(noise_figure_dB/10))
```

The conjugate inner product preserves unit noise gain for independent element noise. The signal gain for a single ray is N |w_bᴴ a(u)|² with peak N. At half-wavelength spacing and B = N the weights form an orthonormal shifted DFT basis. In multipath the reported combining gain is P_b divided by mean element power ‖h‖²/N, expressed in dB. The exact null reporting floor for log conversions is 10⁻³⁰ in linear units. Thermal noise uses k_B = 1.380649 × 10⁻²³ J/K. Power in dBm is 30 + 10 log10(watts). SNR in dB is 10 log10(linear SNR).

## What the agent sees

Reset starts on configured initial_beam or floor(B/2), with no free scan. At decision t the observation contains current noisy GPS and receiver history through t−1. Feature groups concatenate in the configured order and clip to [−1, 1] as float32. Let H be history length and A the age limit in steps. Histories run oldest to newest. Missing values and masks start at zero, with unknown ages set to one.

| Feature | Width | Contents |
| --- | ---: | --- |
| active | 1 | Current index divided by B−1 |
| history | 2H | Selected indices divided by B−1, then validity flags |
| measurements | 3B | Last noisy SNR per beam divided by 60 dB, masks, ages divided by A |
| signal | 2H | Post-action data SNR divided by 60 dB, then validity flags |
| position | 2 | Noisy receiver coordinates relative to RSU divided by 250 m |
| velocity | 2 | Filtered GPS differences divided by 60 m/s |
| trend | 1 | Last two consecutive valid data SNRs differenced and divided by 60 dB, otherwise zero |

GPS adds independent Gaussian coordinate errors. The velocity estimate starts at zero and blends 20% of the latest noisy displacement divided by Δt with 80% of its previous estimate. Pilot and data feedback add independent Gaussian errors in dB. A measurement made on step t is one step old in the next observation. Entries older than A are masked and zeroed. The latest data feedback supersedes the pilot for the selected beam when data time is positive. There is no free feedback in an interval consumed entirely by overhead.

## Decision order and reward

1. Receive the action before revealing any sample from the current channel. Compute the hidden snapshot at pose t.
2. Action 0 holds. Actions 1 through B request beam action−1 with no pilot. B+1 probes the clipped neighbourhood ordered by distance from the active index, lower index first on ties. B+2 scans from 0 through B−1.
3. Charge pilot_s per tested beam. The scan stops at the time budget. An unfinished pilot consumes its elapsed time and produces no reading. Choose the largest noisy completed reading with first-candidate tie breaking. Keep the old beam if no reading completed. A distinct target switches only if the full switch_s fits. Otherwise keep the old beam and use any remainder for data. No work carries into the next step.
4. Use physical SNR on the resulting beam for the scalar reward. Update receiver memory, advance one step and sample GPS. The end of the trajectory terminates the episode. An earlier max_steps limit truncates it. A tie counts as termination. Reset is required after either outcome.

```text
data_fraction = max(0, 1 − (measurement_s + switching_s)/Δt)
raw_se        = log2(1 + SNR_selected_linear)
effective_se  = data_fraction × raw_se
reward        = effective_se − outage_penalty × I[SNR_selected_dB < outage_db]
```

Outage denotes a weak selected link even if the interval had no data time. No extra switching penalty applies. A default 64-beam sweep costs 12.8 ms. Changing beams costs another 0.5 ms, leaving 6.7 ms of a 20 ms decision. Standard info contains only the selected index, switch flag, completed pilot count, two time costs and data fraction. `env.diagnostics()` returns the completed transition including reward components, pose and hidden snapshot. Keep it inside offline evaluation. Python object access is not a security boundary.

## Interpreting simulated results

- Throughput in Mbit/s is effective spectral efficiency in bit/s/Hz times bandwidth in Hz divided by one million. It is an ideal rate estimate. It omits coding, scheduling, packet errors, retransmissions and all protocol overhead beyond the explicit time costs.
- Per-step means include every decision. Logarithmic quantities are averaged in their reported units. Outage and alignment are fractions of decisions. Measurement and switching fractions use total elapsed time.
- The offline oracle maximises current true beam SNR, breaking ties by lowest index. Alignment is exact index agreement. Misalignment is absolute angular separation between the selected and oracle codewords. Multipath can shift the best codeword away from the geometric RSU bearing.
- For an obstruction with at least one outage, recovery measures time from the first clear interval to the first clear, non-outage interval with positive data time. Zero means usable on the first clear sample. Null indicates no outage or a censored recovery, distinguished by flags. The next obstruction or end of observation censors waiting. This metric does not establish that blockage caused every outage.

## Validity envelope

Use this 2D far-field model for controlled comparisons at vehicular ranges of tens to a few hundred metres. The radio accepts 24–100 GHz. The examples exercise 28 and 60 GHz. Check the far-field condition for each array and source distance, especially for large arrays. The loss floor below one metre is a numerical safeguard. There is no calibration against field data, full 3GPP implementation, antenna hardware, elevation, body rotation, oxygen absorption, multi-user interference or delay-resolved wideband response.

Each interval freezes one narrowband snapshot, even during a scan. At high speeds the default 20 ms step can span many phase cycles. It resolves sampled link choices but can alias Doppler and miss fades. To study phase evolution choose Δt well below λ/(2v_max) and adjust scan times and segment counts consistently. The synthetic numbers are unsuitable for link certification or claims of field performance.
