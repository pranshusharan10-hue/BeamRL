import { memo } from "react";
import type { Trace } from "./data";

export function project(
  x: number,
  y: number,
  tx: number,
  ty: number,
  scale: number,
) {
  const a = -0.195;
  return [
    360 + scale * ((x - tx) * Math.cos(a) + (y - ty) * Math.sin(a)),
    180 + scale * ((x - tx) * Math.sin(a) - (y - ty) * Math.cos(a)),
  ];
}
const road = "#324956";
const Street = memo(function Street({ t }: { t: Trace }) {
  const [xx, yy] = t.rsu,
    scale = scaleFor(t);
  const path = t.frames.map((f) => project(f[0], f[1], xx, yy - 14, scale));
  const start = path[0],
    end = path.at(-1)!;
  function ext(p: number[], q: number[]) {
    return [p[0] + (p[0] - q[0]) * 140, p[1] + (p[1] - q[1]) * 140];
  }
  const route = [
    ext(start, path[1] ?? start),
    ...path,
    ext(end, path.at(-2) ?? end),
  ]
    .map((p) => p.join(","))
    .join(" ");
  return (
    <g>
      <defs>
        <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M24 0H0V24" stroke="#254154" strokeWidth=".65" fill="none" />
          <circle r="1.3" fill="#578294" />
        </pattern>
        <linearGradient id="lobe">
          <stop stopColor="#59ffcf" stopOpacity=".88" />
          <stop offset="1" stopColor="#00d6a0" stopOpacity=".03" />
        </linearGradient>
        <radialGradient id="halo">
          <stop stopColor="#22edbe" stopOpacity=".24" />
          <stop offset="1" stopColor="#22edbe" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="720" height="360" fill="url(#grid)" />
      <g
        transform="rotate(-11 360 190)"
        stroke="#254355"
        fill="#132f40"
        opacity=".65"
      >
        {[
          [-20, 50, 110, 72],
          [104, 50, 48, 72],
          [169, 50, 64, 32],
          [169, 92, 64, 30],
          [497, 60, 116, 54],
          [635, 58, 97, 59],
          [560, 126, 54, 18],
          [31, 328, 99, 42],
          [510, 330, 88, 69],
          [620, 335, 122, 60],
        ].map(([x, y, w, h], i) => (
          <rect key={i} x={x} y={y} width={w} height={h} rx="4" />
        ))}
      </g>
      {[74, 148, 222, 296].map((r) => (
        <circle
          key={r}
          cx={project(xx, yy, xx, yy - 14, scale)[0]}
          cy={project(xx, yy, xx, yy - 14, scale)[1]}
          r={r}
          fill="none"
          stroke="#466477"
          strokeDasharray="3 7"
          opacity=".62"
        />
      ))}
      {[
        ["#071622", 64],
        ["#638090", 60],
        [road, 58],
        ["#9cafb6", 48],
        [road, 46],
      ].map(([c, w]) => (
        <polyline
          key={w}
          points={route}
          fill="none"
          stroke={String(c)}
          strokeWidth={w}
          transform="translate(2 11)"
        />
      ))}
      <polyline
        points={route}
        fill="none"
        stroke="#adc0c8"
        strokeWidth="1.8"
        strokeDasharray="19 13"
        transform="translate(2 11)"
      />
    </g>
  );
});
function scaleFor(t: Trace) {
  return t.scenario === "interstate"
    ? 2.27
    : t.scenario === "avenue-east"
      ? 5.45
      : 3.46;
}
export function Scene({ t, i, other }: { t: Trace; i: number; other?: Trace }) {
  const f = t.frames[i],
    [rx, ry] = t.rsu,
    scale = scaleFor(t);
  const point = (x: number, y: number) => project(x, y, rx, ry - 14, scale);
  const [x, y] = point(f[0], f[1]),
    [u, v] = point(rx, ry);
  const next = t.frames[Math.min(t.frames.length - 1, i + 1)],
    prev = t.frames[Math.max(0, i - 1)];
  const yaw =
    -11.17 - (Math.atan2(next[1] - prev[1], next[0] - prev[0]) * 180) / Math.PI;
  const angle = (b: number) =>
    -11.17 - (Math.acos((2 * b + 1) / 64 - 1) * 180) / Math.PI;
  const len = Math.hypot(u - x, v - y) * 1.26;
  const blocked = f[7] > 0;
  const labelX = Math.min(606, Math.max(9, x - 51));
  const labelY = y > 294 ? y - 48 : y + 56;
  return (
    <svg
      role="img"
      aria-label={
        "Vehicle at " +
        f[0].toFixed(1) +
        " metres east of station, beam " +
        f[2]
      }
      viewBox="0 0 720 360"
      className="map"
    >
      <Street t={t} />
      <line
        x1={x}
        x2={u}
        y1={y}
        y2={v}
        stroke="#e4fff8"
        strokeDasharray="4 5"
        opacity=".65"
      />
      <g transform={`translate(${x} ${y}) rotate(${angle(f[2])})`}>
        <path
          d={`M0 0 Q${len * 0.98} -44 ${len} 0 Q${len * 0.98} 44 0 0`}
          fill={blocked ? "#ff94694a" : "url(#lobe)"}
          stroke={blocked ? "#ff9469" : "#43fbc3"}
          strokeOpacity=".6"
        />
        <path
          d={"M0 0H" + len}
          stroke={blocked ? "#ff9469" : "#71ffda"}
          strokeWidth="2"
        />
      </g>
      {other && (
        <path
          transform={`translate(${x} ${y}) rotate(${angle(other.frames[i][2])})`}
          d={"M0 0H" + len}
          stroke="#ffb676"
          strokeDasharray="7 4"
          strokeWidth="2.5"
        />
      )}
      <g transform={`translate(${u} ${v})`}>
        <circle r="87" fill="url(#halo)" />
        <circle r="26" fill="#0a2737" stroke="#59f1c9" />
        <path
          d="M-15 15H15 M-10 15L0-5L10 15 M-6 6H6 M-9 -14Q-17 -6-9 2 M9 -14Q17 -6 9 2 M-5 -11Q-10 -6-5-1 M5 -11Q10 -6 5-1"
          fill="none"
          stroke="#69ffd4"
          strokeWidth="2.1"
          strokeLinecap="round"
        />
        <circle cy="-6" r="3" fill="#70ffcf" />
        <text y="-39" textAnchor="middle">
          ROADSIDE UNIT
        </text>
      </g>
      <g transform={`translate(${x} ${y}) rotate(${yaw})`}>
        <rect x="-23" y="-8" rx="6" width="46" height="19" fill="#041821" />
        <rect x="-22" y="-9" rx="6" width="44" height="18" fill="#eafffa" />
        <path d="M-16-6L-12-8H9L15-6V6L9 8H-12L-16 6Z" fill="#0a3141" />
        <rect x="-10" y="-6" width="16" height="12" rx="2" fill="#adf7df" />
        <path d="M19-6V-2 M19 2V6" stroke="#f7d879" strokeWidth="3" />
        <path d="M-21-6V-2 M-21 2V6" stroke="#fe714c" strokeWidth="3" />
      </g>
      <rect
        x={labelX}
        y={labelY - 19}
        rx="4"
        width="102"
        height="27"
        fill="#061c2b"
        stroke="#527280"
      />
      <text x={labelX + 51} y={labelY} textAnchor="middle">
        BEAM {String(f[2]).padStart(2, "0")}
      </text>
      {blocked && (
        <g>
          <rect x="22" y="19" width="161" height="31" rx="5" fill="#763312" />
          <text x="34" y="40">
            BLOCKED · {f[7]} dB
          </text>
        </g>
      )}
    </svg>
  );
}
