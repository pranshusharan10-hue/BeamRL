import { useState, useEffect, useMemo } from "react";
import { Activity, Play, Pause, RotateCcw, PlugZap, Radio } from "lucide-react";
import { Scene } from "./Scene";
import {
  action,
  api,
  fmt,
  match,
  paired,
  read,
  replayUrl,
  scenarios,
  series,
  trace,
  type Trace,
  type Report,
} from "./data";

type Selection = {
  scenario: string;
  policy: string;
  compare: string;
  seed?: number;
};
const start: Selection = {
  scenario: "crossing",
  policy: "kalman",
  compare: "",
};
function Player({
  t,
  other,
  small,
}: {
  t: Trace;
  other?: Trace;
  small: boolean;
}) {
  const [i, set] = useState(small ? 144 : 0),
    [playing, play] = useState(false),
    [speed, rate] = useState(0.5);
  const end = t.frames.length - 1,
    f = t.frames[i],
    second = other?.frames[i];
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(
      () => set((n) => Math.min(end, n + 1)),
      (1000 * t.dt) / speed,
    );
    return () => clearInterval(timer);
  }, [playing, speed, t, end]);
  useEffect(() => {
    if (i === end && playing) {
      const task = setTimeout(() => play(false), 0);
      return () => clearTimeout(task);
    }
  }, [i, end, playing]);
  const paths = useMemo(
    () =>
      [t, other].map(
        (s) =>
          s &&
          series(
            s.frames.map((r) => r[5]),
            720,
            74,
            1600,
          ),
      ),
    [t, other],
  );
  return (
    <div className="instrument">
      <div className="strip">
        <span>
          <Radio size={15} /> {scenarios[t.scenario]}
        </span>
        <span>
          {t.mode === "computed" ? "New simulation" : "Trace replay"} ·{" "}
          {t.policy}
        </span>
      </div>
      <Scene t={t} i={i} other={other} />
      <div className="readings">
        {[
          ["SNR", f[4], "dB"],
          ["Throughput", f[5], "Mbps"],
          ["Efficiency", f[6], "bit/s/Hz"],
        ].map(([title, v, u], j) => (
          <div key={title}>
            <span>{title}</span>
            <b>
              {Number(v).toFixed(j === 1 ? 0 : 2)} <small>{u}</small>
            </b>
            {second && <strong>{fmt(second[j + 4])}</strong>}
          </div>
        ))}
      </div>
      {!small && (
        <>
          <div className="activity">
            <span>{action(f[8])}</span>
            <span>Scan {fmt(f[9] * 1000)} ms</span>
            <span>Switch {fmt(f[10] * 1000)} ms</span>
            <span>{f[7] ? f[7] + " dB blockage" : "Clear"}</span>
          </div>
          {second && (
            <div className="activity alt">
              {other?.policy} · Beam {second[2]} · {action(second[8])} · Scan{" "}
              {fmt(second[9] * 1000)} ms · Switch {fmt(second[10] * 1000)} ms
            </div>
          )}
          <div className="plot">
            <div className="strip">
              <span>
                <Activity size={15} /> Estimated Mbps
              </span>
              <span>0 – 1,600 · shaded blockage</span>
            </div>
            <svg
              viewBox="0 0 720 74"
              preserveAspectRatio="none"
              role="img"
              aria-label="Throughput by step"
            >
              {t.frames.map((r, k) =>
                r[7] > 0 ? (
                  <rect
                    key={k}
                    x={(k * 720) / Math.max(1, end)}
                    width={720 / Math.max(1, end) + 0.25}
                    height="74"
                    fill="#ff8c5c33"
                  />
                ) : null,
              )}
              {paths.map(
                (p, k) =>
                  p && (
                    <polyline
                      key={k}
                      points={p}
                      stroke={k ? "#ffb676" : "#6cf8cb"}
                      fill="none"
                      strokeWidth="1.6"
                    />
                  ),
              )}
              <path
                d={`M${(720 * i) / Math.max(1, end)} 0v74`}
                stroke="white"
                strokeWidth="2"
              />
            </svg>
          </div>
        </>
      )}
      <div className="transport">
        <button
          className="round"
          aria-label={playing ? "Pause" : "Play"}
          onClick={() => {
            if (i === end) set(0);
            play(!playing);
          }}
        >
          {playing ? (
            <Pause size={16} />
          ) : (
            <Play size={16} fill="currentColor" />
          )}
        </button>
        <button
          aria-label="Restart"
          onClick={() => {
            set(0);
            play(false);
          }}
        >
          <RotateCcw size={17} />
        </button>
        <input
          aria-label="Timeline"
          type="range"
          value={i}
          min="0"
          max={end}
          onChange={(e) => {
            play(false);
            set(+e.target.value);
          }}
        />
        <output>{fmt(i * t.dt)} s</output>
        <select
          aria-label="Playback speed"
          value={speed}
          onChange={(e) => rate(+e.target.value)}
        >
          {[0.25, 0.5, 1, 2].map((v) => (
            <option key={v} value={v}>
              {v}×
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}
export function Loader({
  selection,
  small = false,
  reset,
}: {
  selection: Selection;
  small?: boolean;
  reset?: () => void;
}) {
  const [tracks, show] = useState<Trace[]>(),
    [error, fail] = useState(false);
  const { scenario, policy, compare, seed } = selection;
  useEffect(() => {
    const c = new AbortController();
    async function get(p: string) {
      const body =
        seed === undefined ? undefined : { policy: p, scenario, seed };
      const url = body ? api + "/api/v1/simulate" : replayUrl(scenario, p);
      return match(
        trace.parse(await read(url, c.signal, body)),
        scenario,
        p,
        seed,
      );
    }
    Promise.all([policy, compare].filter(Boolean).map(get))
      .then((data) => {
        if (
          data.some(
            (t) =>
              t.seed !== data[0].seed ||
              t.frames.length !== data[0].frames.length,
          )
        )
          throw Error();
        if (!c.signal.aborted) show(data);
      })
      .catch(() => {
        if (!c.signal.aborted) fail(true);
      });
    return () => c.abort();
  }, [scenario, policy, compare, seed]);
  if (error)
    return (
      <div className="notice" role="alert">
        {seed === undefined
          ? "Trace unavailable."
          : "Simulation unavailable. Check the API connection or policy."}{" "}
        {reset && (
          <button className="primary" onClick={reset}>
            Return to replay
          </button>
        )}
      </div>
    );
  if (!tracks)
    return (
      <div className="notice" role="status">
        Loading radio trace…
      </div>
    );
  return <Player t={tracks[0]} other={tracks[1]} small={small} />;
}
export function Preview() {
  return <Loader selection={start} small />;
}
export function Lab({ data }: { data: Report }) {
  const [selection, choose] = useState(start),
    [seed, input] = useState("2026"),
    [run, count] = useState(0);
  const { scenario, policy, compare } = selection;
  const route = data.scenarios.find((r) => r.id === scenario)!;
  const active = selection.seed !== undefined;
  const reset = (v: Partial<Selection>) => {
    choose({ ...selection, ...v, seed: undefined });
    count((n) => n + 1);
  };
  const options = [...data.simulation.rows, ...paired.controllers].map((p) => (
    <option key={p.id} value={p.id}>
      {p.name}
    </option>
  ));
  return (
    <>
      <div className="kicker">Synthetic · 20 ms decisions</div>
      <h1>Simulation lab</h1>
      <div className="workbench">
        <aside>
          <label>
            Route
            <select
              value={scenario}
              onChange={(e) => reset({ scenario: e.target.value })}
            >
              {data.scenarios.map((r) => (
                <option key={r.id} value={r.id}>
                  {scenarios[r.id]}
                </option>
              ))}
            </select>
          </label>
          <p>
            {route.kmh} km/h initial · {route.ghz} GHz
          </p>
          <label>
            <span>
              <i />
              Policy
            </span>
            <select
              value={policy}
              onChange={(e) =>
                reset({
                  policy: e.target.value,
                  compare: e.target.value === compare ? "" : compare,
                })
              }
            >
              {options}
            </select>
          </label>
          <label>
            <span>
              <i className="orange" />
              Compare with
            </span>
            <select
              value={compare}
              onChange={(e) => reset({ compare: e.target.value })}
            >
              <option value="">No comparison</option>
              {options.filter((o) => o.key !== policy)}
            </select>
          </label>
          <hr />
          <b className="flex">
            <PlugZap size={17} />
            Connected simulation
          </b>
          {!api ? (
            <p>
              Static replay mode. Set NEXT_PUBLIC_API_URL to enable new
              simulations.
            </p>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                choose({ ...selection, seed: Number(seed) });
                count((n) => n + 1);
              }}
            >
              <label>
                Environment seed
                <input
                  type="number"
                  required
                  min={0}
                  max={2147483647}
                  value={seed}
                  onChange={(e) => input(e.target.value)}
                />
              </label>
              {[policy, compare].includes("oracle") ? (
                <p>Privileged oracle is replay only.</p>
              ) : (
                <button className="primary">Run simulation</button>
              )}
              {active && (
                <button type="button" onClick={() => reset({})}>
                  Use replay
                </button>
              )}
            </form>
          )}
        </aside>
        <section>
          <Loader
            key={JSON.stringify([selection, run])}
            selection={selection}
            reset={() => reset(start)}
          />
          <p className="caption">
            {active
              ? "Requested simulation · seed " + selection.seed
              : "Precomputed · seed " +
                (510000 + 2 * data.scenarios.indexOf(route))}{" "}
            · Beam 0–63 · Receiver direction shown with an exaggerated width.
            Dashed white line marks the path to the station. Changing a selector
            restores replay.
          </p>
          {paired.controllers
            .filter((p) => p.id === policy || p.id === compare)
            .filter((p) => p.model)
            .map((p) => (
              <p className="caption" key={p.id}>
                {p.name} · validation-selected fit {p.model}
              </p>
            ))}
        </section>
      </div>
    </>
  );
}
