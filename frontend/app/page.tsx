"use client";
import { useEffect, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Menu,
  X,
  RadioTower,
  ChartNoAxesCombined,
  Route,
} from "lucide-react";
import { report, repo, read, type Report } from "./data";
import { Lab, Preview } from "./Lab";
import { Benchmarks, Measurements, Research, Methods } from "./Results";

const tabs = {
  home: "Overview",
  lab: "Simulation lab",
  benchmarks: "Benchmarks",
  measurements: "DeepSense",
  research: "Research",
  methods: "Methods",
};
type Page = keyof typeof tabs;
function Home({ data }: { data: Report }) {
  return (
    <>
      <div className="hero">
        <div className="wrap split">
          <div>
            <div className="kicker">
              <span className="pulse" />
              mmWave · Vehicular networks
            </div>
            <h1>
              Tracking beams
              <br />
              at{" "}
              <em>
                highway
                <br className="break" /> speeds.
              </em>
            </h1>
            <p>
              A moving vehicle has milliseconds to aim its antenna. Explore how
              tracking, probing and learned decisions keep a directional radio
              link connected.
            </p>
            <div className="links">
              <a className="primary" href="#lab">
                Open simulation lab <ArrowRight size={18} />
              </a>
              <a href="#benchmarks">
                View results <ArrowUpRight size={17} />
              </a>
            </div>
          </div>
          <Preview />
        </div>
      </div>
      <div className="wrap">
        <div className="summary">
          {[
            [data.simulation.rows.length, "Policies compared"],
            [64, "Receiver beams"],
            ["20 ms", "Decision interval"],
            [
              Object.values(data.provenance.counts)
                .reduce((a, b) => a + b, 0)
                .toLocaleString("en-US"),
              "DeepSense samples",
            ],
          ].map(([n, label]) => (
            <div key={label}>
              <strong>{n}</strong>
              <span>{label}</span>
            </div>
          ))}
        </div>
        <section className="intro">
          <div className="kicker">The experiment</div>
          <h2>When is it worth looking again?</h2>
          <p>
            A full sweep takes 12.8 ms out of a simulated 20 ms interval.
            Spending less time scanning leaves more time to send data, but a
            missed beam can cost the link.
          </p>
        </section>
        <div className="columns">
          {[
            [
              Route,
              "Simulate the road",
              "Generate motion, multipath, blockage and noisy measurements on paired routes.",
              "methods",
            ],
            [
              RadioTower,
              "Select a beam",
              "Hold, steer, probe nearby beams or pay for a full sweep. Compare rules with DQN and PPO.",
              "research",
            ],
            [
              ChartNoAxesCombined,
              "Check the evidence",
              "Test against a privileged reference and explore a separate replay of measured receiver power.",
              "measurements",
            ],
          ].map(([Icon, title, body, link]) => (
            <a key={String(title)} href={"#" + link}>
              <Icon size={26} />
              <h3>{String(title)} ↗</h3>
              <p>{String(body)}</p>
            </a>
          ))}
        </div>
      </div>
    </>
  );
}

export default function App() {
  const [page, navigate] = useState<Page>("home"),
    [open, toggle] = useState(false);
  const [data, load] = useState<Report>(),
    [error, fail] = useState(false);
  useEffect(() => {
    function route() {
      const value = window.location.hash.slice(1);
      navigate(Object.hasOwn(tabs, value) ? (value as Page) : "home");
      toggle(false);
      window.scrollTo(0, 0);
    }
    route();
    window.addEventListener("hashchange", route);
    const c = new AbortController();
    read("/release/report.json", c.signal)
      .then((raw) => load(report.parse(raw)))
      .catch(() => {
        if (!c.signal.aborted) fail(true);
      });
    return () => {
      window.removeEventListener("hashchange", route);
      c.abort();
    };
  }, []);
  return (
    <>
      <header>
        <div className="wrap">
          <a href="#home" className="brand">
            <svg
              width="35"
              height="35"
              viewBox="0 0 36 36"
              fill="none"
              stroke="currentColor"
              strokeWidth="3.5"
              strokeLinecap="round"
              aria-hidden="true"
            >
              <path d="M5 25Q16 25 16 14M5 17Q9 17 9 13M5 32Q23 32 23 13M16 5h14v14" />
            </svg>
            Beam<span>RL</span>
          </a>
          <nav className={open ? "opened" : ""} aria-label="Primary">
            {Object.entries(tabs).map(([id, label]) => (
              <a
                key={id}
                href={"#" + id}
                aria-current={page === id ? "page" : undefined}
                onClick={() => toggle(false)}
              >
                {label}
              </a>
            ))}
          </nav>
          <a className="source" href={repo}>
            GitHub <ArrowUpRight size={15} />
          </a>
          <button
            aria-label="Menu"
            className="menu"
            aria-expanded={open}
            onClick={() => toggle(!open)}
          >
            {open ? <X /> : <Menu />}
          </button>
        </div>
      </header>
      <main className={page === "home" ? "" : "wrap content"}>
        {error ? (
          <div role="alert" className="notice">
            Release data unavailable.{" "}
            <button onClick={() => location.reload()}>Reload</button>
          </div>
        ) : !data ? (
          <div className="notice" role="status">
            Loading research data…
          </div>
        ) : page === "home" ? (
          <Home data={data} />
        ) : page === "lab" ? (
          <Lab data={data} />
        ) : page === "benchmarks" ? (
          <Benchmarks data={data} />
        ) : page === "measurements" ? (
          <Measurements data={data} />
        ) : page === "research" ? (
          <Research data={data} />
        ) : (
          <Methods />
        )}
      </main>
      <footer className="wrap">
        BeamRL · 1.0.0-rc.1 <a href="/notices.txt">Licenses</a>
        <a href="/release/index.json">Artifact manifest ↗</a>
      </footer>
    </>
  );
}
