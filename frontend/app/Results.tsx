import { useState } from "react";
import { Download } from "lucide-react";
import { fmt, paired, pct, repo, type Report } from "./data";

type Props = { data: Report };
function Export() {
  return (
    <a className="download" href="/release/report.json" download>
      <Download size={16} /> Export report · JSON
    </a>
  );
}
const choices = ["Hold", "Direct", "Probe", "Sweep"];
export function Distribution({ values }: { values: number[] }) {
  return (
    <>
      <div className="stack">
        {values.map((v, j) => (
          <span
            key={j}
            title={choices[j] + " " + pct(v)}
            style={{ width: v * 100 + "%" }}
          />
        ))}
      </div>
      <div className="legend">
        {values.map((v, j) => (
          <span key={j}>
            {choices[j]} {pct(v)}
          </span>
        ))}
      </div>
    </>
  );
}
export function Benchmarks({ data }: Props) {
  const [selected, pick] = useState("candidate");
  const [metric, sort] = useState<"mbps" | "aligned" | "scan" | "outage">(
    "mbps",
  );
  const rows = [...data.simulation.rows].sort(
    (a, b) =>
      (["scan", "outage"].includes(metric) ? 1 : -1) * (a[metric] - b[metric]),
  );
  const r = rows.find((x) => x.id === selected)!;
  return (
    <>
      <div className="kicker">Synthetic · Final evaluation</div>
      <h1>Policy benchmarks</h1>
      <p>
        Four routes, two seeds each. Kalman delivered the highest mean
        throughput among controllers with access to receiver observations. The
        oracle sees the best beam in advance.
      </p>
      <div className="toolbar">
        <label>
          Order by{" "}
          <select
            value={metric}
            onChange={(e) => sort(e.target.value as typeof metric)}
          >
            <option value="mbps">Throughput</option>
            <option value="aligned">Alignment</option>
            <option value="outage">Lowest outage</option>
            <option value="scan">Lowest scan cost</option>
          </select>
        </label>
        <Export />
      </div>
      <div className="table">
        <table>
          <thead>
            <tr>
              {[
                "Policy",
                "Est. Mbps",
                "SD",
                "bit/s/Hz",
                "Outage",
                "Scan",
                "Switch time",
                "Switches/run",
                "Aligned",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.id} className={m.id === selected ? "chosen" : ""}>
                <td>
                  <button
                    aria-pressed={m.id === selected}
                    onClick={() => pick(m.id)}
                  >
                    {m.name}
                  </button>
                </td>
                <td>
                  <span
                    className="bar"
                    title={fmt(m.mbps) + " Mbps"}
                    style={{ backgroundSize: m.mbps / 8 + "% 100%" }}
                  >
                    {fmt(m.mbps)}
                  </span>
                </td>
                {[
                  fmt(m.sd),
                  fmt(m.se),
                  pct(m.outage),
                  pct(m.scan),
                  pct(m.switch),
                  fmt(m.switches),
                  pct(m.aligned),
                ].map((v, i) => (
                  <td key={i}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="caption">
        Select a policy for its action mix. SD is the sample standard deviation
        of Mbps across eight episodes after averaging training seeds. Scan and
        switch time are fractions of each interval.
      </p>
      <h2>{r.name} decisions</h2>
      <Distribution values={r.actions} />
      <p>
        {r.training_sd === null
          ? "Single frozen controller."
          : "Three training seeds. SD of seed means was " +
            fmt(r.training_sd) +
            " Mbps."}{" "}
        Episode means in route order (Mbps) — {r.episodes.map(fmt).join(" · ")}.
      </p>
      <PairedBenchmarks />
    </>
  );
}

const pairedLabels: Record<string, string> = {
  kalman: "Kalman",
  proposal: "Always propose",
  candidate: "Candidate PPO (seed 43)",
  original: "Paired1 PPO",
  recovery: "Paired1 with recovery",
  ...Object.fromEntries(paired.controllers.map((p) => [p.id, p.name])),
};
function PairedBenchmarks() {
  const [study, setStudy] = useState<keyof typeof paired.synthetic>("fresh");
  const group = paired.synthetic[study];
  const kalman = group.comparisons.kalman;
  const interval = kalman.ci95?.mbps;
  const name = study === "confirmation" ? "Paired1 with recovery" : "Paired1";
  return (
    <section>
      <h2>Paired-policy study</h2>
      <div className="toolbar">
        <label>
          Paired evaluation{" "}
          <select
            value={study}
            onChange={(e) => setStudy(e.target.value as typeof study)}
          >
            <option value="fresh">80 fresh simulated episodes</option>
            <option value="confirmation">80 recovery episodes</option>
            <option value="history">8 historical episodes</option>
          </select>
        </label>
        <a className="download" href="/paired/report.json" download>
          <Download size={16} /> Export paired study
        </a>
      </div>
      <p>
        Saved synthetic results for {group.episodes} matched episodes. Learned
        rows average five independent fits. Scans and switching use the original
        simulator costs.
      </p>
      <div className="table">
        <table>
          <thead>
            <tr>
              {[
                "Policy",
                "Est. Mbps",
                "Outage",
                "Scan",
                "Changed beam",
                "Aligned",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(group.policies)
              .sort((a, b) => b[1].mbps - a[1].mbps)
              .map(([key, m]) => (
                <tr key={key}>
                  <td>{pairedLabels[key] ?? key}</td>
                  <td>{fmt(m.mbps)}</td>
                  {[
                    m.outage_pct,
                    m.scan_pct,
                    m.switch_pct,
                    m.alignment_pct,
                  ].map((v, i) => (
                    <td key={i}>{fmt(v)}%</td>
                  ))}
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <p>
        {name} gained {fmt(kalman.delta.mbps)} Mbps versus Kalman, with{" "}
        {kalman.wins}/{kalman.count} episode wins.
        {interval && (
          <>
            {" "}
            The reported paired 95% interval was [{interval.map(fmt).join(", ")}
            ] Mbps.
          </>
        )}{" "}
        Outage changed by {fmt(kalman.delta.outage_pct)} percentage points.
      </p>
      {study === "fresh" && (
        <p>
          Paired6 had a higher mean than Paired1. The paired difference interval
          for Paired1 minus Paired6 includes zero. Validation selected Paired1
          before final testing.
        </p>
      )}
      <p className="caption">
        Conditional on four simulated route geometries and the shared training
        bank. Lab traces use one validation-selected fit on the historical
        routes.
      </p>
    </section>
  );
}

const policies: Record<string, string> = {
  ranker: "MLP + sweep",
  anchor: "Hold + sweep",
  greedy: "Greedy",
  periodic: "Full sweep",
  bandit: "Contextual bandit",
  dqn: "Replay DQN",
};
export function Measurements({ data }: Props) {
  const [group, change] = useState<"external" | "followup">("external");
  const rows = data.replay[group],
    p = data.provenance;
  return (
    <>
      <div className="kicker">Recorded power · DeepSense 6G</div>
      <h1>Measurement replay</h1>
      <p>
        How often can a receiver find the strongest recorded beam without
        testing all 64? Replay reveals only the measurements each policy would
        have requested.
      </p>
      <div className="toolbar">
        <label>
          Evaluation{" "}
          <select
            value={group}
            onChange={(e) => change(e.target.value as typeof group)}
          >
            <option value="external">New scenarios 1–3</option>
            <option value="followup">Follow-up 8–9</option>
          </select>
        </label>
        <Export />
      </div>
      <h3>
        {rows.ranker.samples.toLocaleString("en-US")} samples ·{" "}
        {rows.ranker.tracks} tracks
      </h3>
      <div className="table">
        <table>
          <thead>
            <tr>
              {[
                "Policy",
                "Top-1",
                "Retention",
                "Scan",
                "Switched",
                "Prior top-1",
                "Prior top-3",
                "Top-3 n",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(rows)
              .sort((a, b) => b[1].retention - a[1].retention)
              .map(([id, m]) => (
                <tr key={id} className={id === "ranker" ? "chosen" : ""}>
                  <td>{policies[id]}</td>
                  <td>{pct(m.top1)}</td>
                  <td>{pct(m.retention)}</td>
                  <td>{pct(m.scan)}</td>
                  <td>{pct(m.switched)}</td>
                  <td>{m.prior_top1 === null ? "—" : pct(m.prior_top1)}</td>
                  <td>{m.prior_top3 === null ? "—" : pct(m.prior_top3)}</td>
                  <td>{m.prior_top3_n || "—"}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <p className="caption">
        Top-1 scores the selected beam after any paid scan. Prior rankings are
        scored before scanning, only where available. Retention averages
        selected / strongest raw power per row. Switched is the fraction of
        decisions changing beam.
      </p>
      <h2>What did ranking add?</h2>
      <p>
        Both periodic anchors sweep every fifth row starting at reset. The MLP
        ranks beams between scans using motion, position and the previous paid
        sweep.{" "}
        {group === "external"
          ? "It improved exact matches over holding but retained less power."
          : "Holding won both metrics on this previously examined pair, which shares a base-station site."}{" "}
        The full-sweep row measures every beam every time. Scan costs assume 0.2
        ms per pilot at a nominal 9.2 Hz.
      </p>
      <h2>Paired-study recorded scheduling</h2>
      <p>
        Follow-up on the previously examined scenarios. The learned scheduler
        uses a fixed pilot-budget cap. Ten-row sweep plus local probing is an
        exploratory comparator. Retention and best-beam accuracy refer to
        recorded power, with assumed scan time.
      </p>
      <div className="table">
        <table>
          <thead>
            <tr>
              {[
                "Controller",
                "Power retention",
                "Top-1",
                "Scan",
                "Changed beam",
              ].map((k) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(paired.recorded[group].policies).map(([key, m]) => (
              <tr key={key}>
                <td>
                  {
                    {
                      anchor: "Five-row sweep + hold",
                      learned: "Learned scheduling",
                      ten_row: "Ten-row sweep + probe",
                    }[key]
                  }
                </td>
                {[m.retention, m.top1, m.scan, m.switched].map((v, i) => (
                  <td key={i}>{pct(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="caption">
        {paired.recorded[group].samples.toLocaleString("en-US")} rows ·{" "}
        {paired.recorded[group].tracks} tracks. Saved replay aggregates, five
        learned fits.
      </p>
      <h2>Dataset provenance</h2>
      <p>
        <a
          href={
            "https://github.com/jmoraispk/Position-Beam-Prediction/tree/" +
            p.revision
          }
        >
          Morais et al. position–beam export ↗
        </a>{" "}
        · revision {p.revision.slice(0, 10)}. Only aggregates are shown. Raw
        power cannot establish calibrated SNR, network throughput or hardware
        outage.
      </p>
      <div className="columns counts">
        {Object.entries(p.counts).map(([id, n]) => (
          <div key={id}>
            Scenario {id} ·{" "}
            {+id < 4
              ? "New evaluation"
              : +id < 7
                ? "Training"
                : +id === 7
                  ? "Validation"
                  : "Follow-up"}
            <b>{n.toLocaleString("en-US")} samples</b>
          </div>
        ))}
      </div>
    </>
  );
}

export function Research({ data }: Props) {
  const { curves, runs, controls } = data.history;
  const { historical, timing } = data.ablations;
  const [key, set] = useState("dqn-17");
  const all = {
    ...curves,
    ...Object.fromEntries(runs.map((r) => ["candidate-" + r.seed, r.points])),
  };
  const points: { steps: number; effective_se: number }[] = all[key];
  const scaled = controls.scaled;
  const pilot = controls.pilot;
  const control = (v: number[]) =>
    [v[0], v.slice(1, 65).reduce((x, y) => x + y), v[65], v[66]].map(
      (n) => n / v.reduce((x, y) => x + y),
    );
  return (
    <>
      <div className="kicker">Research log · Training and ablations</div>
      <h1>Does learning help?</h1>
      <p>
        Candidate PPO came within 6.61 estimated Mbps of Kalman, yet always
        taking its proposed beam was slightly faster. The reduced action space
        still produced nearly constant behavior.
      </p>
      <div className="toolbar">
        <label>
          Validation run
          <select value={key} onChange={(e) => set(e.target.value)}>
            {Object.keys(all).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <Export />
      </div>
      <div className="chart">
        <b>Effective spectral efficiency · bit/s/Hz</b>
        <svg
          viewBox="0 0 560 176"
          aria-label="Checkpoint validation curve"
          role="img"
        >
          {[0, 2, 4, 6, 8].map((y) => (
            <g key={y}>
              <path d={"M30 " + (142 - y * 15) + "H540"} stroke="#d3e1e3" />
              <text x="5" y={146 - y * 15}>
                {y}
              </text>
            </g>
          ))}
          <polyline
            points={points
              .map((p, i) =>
                [60 + i * 150, 142 - 15 * p.effective_se].join(","),
              )
              .join(" ")}
            fill="none"
            stroke="#008473"
            strokeWidth="2.5"
          />
          {points.map((p, i) => (
            <g key={p.steps} transform={"translate(" + (60 + i * 150) + " 0)"}>
              <circle cy={142 - 15 * p.effective_se} r="5" fill="#008473">
                <title>
                  {p.steps} steps · {fmt(p.effective_se)} bit/s/Hz
                </title>
              </circle>
              <text y={131 - 15 * p.effective_se} textAnchor="middle">
                {fmt(p.effective_se)}
              </text>
              <text y="165" textAnchor="middle">
                {p.steps}
              </text>
            </g>
          ))}
        </svg>
        <small>Training steps</small>
      </div>
      <h2>Collapse changed form</h2>
      <p>
        The original PPO validation run spent 64% of the interval on sweeps. A
        scaled run shifted to local probes. DQN seed 17 fell from 7.15 to 0.85
        bit/s/Hz between adjacent checkpoints. Validation return selected
        checkpoints before final testing.
      </p>
      <h3>Original PPO · validation</h3>
      <Distribution values={control(pilot)} />
      <h3>Scaled PPO · validation</h3>
      <Distribution values={control(scaled)} />
      {runs.map((r) => (
        <div key={r.seed}>
          <h3>
            Candidate PPO · seed {r.seed} · selected step {r.selected}
          </h3>
          <Distribution
            values={r.points.find((p) => p.steps === r.selected)!.distribution}
          />
        </div>
      ))}
      <h2>Historical controls</h2>
      <p>
        Earlier Phase 3 routes, estimated Mbps. Training SD measures variation
        across three training runs where available. These cases informed later
        work.
      </p>
      <div className="table">
        <table>
          <thead>
            <tr>
              {[
                "Policy",
                "Mean",
                "Train SD",
                "Avenue",
                "Serpentine",
                "Barrier",
                "Motorway",
              ].map((v) => (
                <th key={v}>{v}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[
              "kalman",
              "hybrid",
              "rules_only",
              "no_motion",
              "no_probing",
              "no_recovery",
              "dqn",
              "ppo",
            ].map((k) => {
              const r = historical[k];
              return (
                <tr key={k}>
                  <td>{k.replaceAll("_", " ")}</td>
                  <td>{fmt(r.mbps)}</td>
                  <td>{r.sd === null ? "—" : fmt(r.sd)}</td>
                  {["avenue", "serpentine", "barrier", "motorway"].map((n) => (
                    <td key={n}>{fmt(r.routes[n])}</td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <h2>Decision interval sensitivity</h2>
      <p>
        One historical route and seed per interval. Short intervals can exhaust
        a sweep budget before every pilot completes. Values are estimated Mbps.
      </p>
      <div className="table">
        <table>
          <thead>
            <tr>
              <th>Policy</th>
              <th>20 ms</th>
              <th>10 ms</th>
              <th>5 ms</th>
            </tr>
          </thead>
          <tbody>
            {["kalman", "geometry", "greedy", "periodic"].map((k) => (
              <tr key={k}>
                <td>{k}</td>
                {timing
                  .filter((r) => r.policy === k)
                  .map((r) => (
                    <td key={r.interval_ms}>{fmt(r.mean_throughput_mbps)}</td>
                  ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
export function Methods() {
  return (
    <article>
      <div className="kicker">Methods · Model boundaries</div>
      <h1>From motion to reward</h1>
      <h2>01 / A directional link</h2>
      <p>
        At millimeter wavelengths an antenna array can combine signals in a
        narrow direction. A passing vehicle changes that direction quickly. The
        simulated receiver chooses among 64 steering directions on a 64-element
        linear array. Multipath and blockage can change which beam is strongest.
      </p>
      <h2>02 / A causal decision</h2>
      <p>
        The receiver sees noisy relative position, velocity estimates, past
        signals and ages of earlier measurements. It may hold, target any beam,
        probe up to five neighbors including the current beam, or sweep all 64.
        Each pilot costs 0.2 ms and switching costs 0.5 ms. Feedback arrives
        after the action.
      </p>
      <p>
        Reward is the remaining data fraction times log₂(1 + linear SNR), less
        one for SNR below 0 dB. The 100 MHz bandwidth converts effective
        spectral efficiency into an idealized throughput estimate. The oracle
        uses privileged labels only as a reference.
      </p>
      <h2>03 / Controllers</h2>
      <p>
        A Kalman filter smooths position. A contextual bandit estimates
        immediate utility. DQN learns action values from replayed experience.
        PPO updates a stochastic policy using clipped changes. Adaptive rules
        trigger recovery on persistent loss. Hybrid BeamRL adds motion checks to
        DQN. Candidate PPO chooses hold, steer to a causal proposal, probe or
        sweep.
      </p>
      <h2>04 / Evidence limits</h2>
      <p>
        The synthetic 20 ms snapshots and simplified channel do not demonstrate
        full 3GPP conformance or live performance. The recorded 16-element
        receiver uses a different codebook. A separate model uses training-only
        data, with tracks split on sequence boundaries, invalid rows and
        position jumps. No transfer or statistical superiority has been
        established.
      </p>
      <div className="links">
        <a href={repo}>Source repository ↗</a>
        <a href="https://arxiv.org/abs/2211.09769">DeepSense 6G ↗</a>
        <a href="https://doi.org/10.1109/ICC45041.2023.10279641">
          Position-aided prediction ↗
        </a>
      </div>
    </article>
  );
}
