import { z } from "zod";
import pairedData from "../public/paired/report.json";

const num = z.number(),
  frac = num.min(0).max(1),
  beam = num.int().min(0).max(63);
const id = z.string().regex(/^[a-z0-9_-]+$/);
export const trace = z.object({
  source: z.literal("synthetic"),
  mode: z.enum(["replay", "computed"]),
  scenario: id,
  policy: id,
  seed: num.int(),
  dt: z.literal(0.02),
  rsu: z.tuple([num, num]),
  frames: z
    .array(
      z.tuple([
        num,
        num,
        beam,
        beam,
        num,
        num.nonnegative(),
        num.nonnegative(),
        num,
        num.int().min(0).max(66),
        frac,
        frac,
      ]),
    )
    .min(1)
    .max(400),
});
const point = z.object({ steps: num, effective_se: num });
const distribution = z.array(frac).length(4);
const board = z.object({
  id,
  name: z.string(),
  mbps: num,
  se: num,
  sd: num,
  training_sd: num.nullable(),
  scan: frac,
  switch: frac,
  switches: num,
  aligned: frac,
  outage: frac,
  actions: distribution,
  episodes: z.array(num).length(8),
});
const measured = z.record(
  id,
  z.object({
    top1: frac,
    retention: frac,
    scan: frac,
    switched: frac,
    prior_top1: frac.nullable(),
    prior_top3: frac.nullable(),
    prior_top3_n: num,
    samples: num,
    tracks: num,
  }),
);
export const report = z.object({
  version: z.literal("1.0.0-rc.1"),
  scenarios: z.array(z.object({ id, kmh: num, ghz: num })).min(1),
  simulation: z.object({
    source: z.literal("synthetic"),
    rows: z.array(board).min(1),
  }),
  replay: z.object({
    source: z.literal("recorded-counterfactual"),
    external: measured,
    followup: measured,
  }),
  provenance: z.object({
    counts: z.record(z.string(), num),
    revision: z.string().regex(/^[a-f0-9]{40}$/),
  }),
  history: z.object({
    curves: z.record(z.string(), z.array(point)),
    controls: z.record(id, z.array(num)),
    runs: z.array(
      z.object({
        seed: num,
        selected: num,
        points: z.array(point.extend({ distribution })),
      }),
    ),
  }),
  ablations: z.object({
    historical: z.record(
      id,
      z.object({ mbps: num, sd: num.nullable(), routes: z.record(id, num) }),
    ),
    timing: z.array(
      z.object({ policy: id, interval_ms: num, mean_throughput_mbps: num }),
    ),
  }),
});
export type Trace = z.infer<typeof trace>;
export type Report = z.infer<typeof report>;
const pairedMetrics = z.object({
  mbps: num,
  outage_pct: num,
  scan_pct: num,
  alignment_pct: num,
  switch_pct: num,
});
const pairedSection = z.object({
  episodes: num.int().positive(),
  policies: z.record(id, pairedMetrics),
  comparisons: z.record(
    id,
    z.object({
      delta: pairedMetrics,
      wins: num.int(),
      count: num.int(),
      ci95: z.object({ mbps: z.tuple([num, num]) }).optional(),
    }),
  ),
});
const pairedRecorded = z.object({
  samples: num.int(),
  tracks: num.int(),
  policies: z.record(
    id,
    z.object({
      retention: frac,
      top1: frac,
      scan: frac,
      switched: frac,
    }),
  ),
});
export const pairedSchema = z.object({
  schema: z.literal("beamrl.paired.v1"),
  source: z.literal("synthetic"),
  controllers: z.array(
    z.object({ id, name: z.string(), model: z.string().nullable() }),
  ),
  synthetic: z.object({
    history: pairedSection,
    fresh: pairedSection,
    confirmation: pairedSection,
  }),
  recorded: z.object({
    source: z.literal("recorded-counterfactual"),
    external: pairedRecorded,
    followup: pairedRecorded,
  }),
});
export const paired = pairedSchema.parse(pairedData);
export function replayUrl(scenario: string, policy: string) {
  const root = paired.controllers.some((p) => p.id === policy)
    ? "paired"
    : "release";
  return "/" + root + "/" + scenario + "-" + policy + ".json";
}
export const pct = (v: number) => (v * 100).toFixed(2) + "%";
export const fmt = (v: number) => v.toFixed(2);
export const action = (a: number) =>
  a === 66
    ? "Full sweep"
    : a === 65
      ? "Local probe"
      : a
        ? "Select " + (a - 1)
        : "Hold";
export const scenarios: Record<string, string> = {
  crossing: "Urban crossing",
  ring: "Ring road",
  "avenue-east": "East avenue",
  interstate: "Interstate",
};
export const api = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
export const repo = "https://github.com/pranshusharan10-hue/BeamRL";
export async function read(url: string, signal: AbortSignal, body?: unknown) {
  const res = await fetch(url, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!res.ok) throw Error("Status " + res.status);
  return res.json();
}
export function match(
  t: Trace,
  scenario: string,
  policy: string,
  seed?: number,
) {
  if (
    t.policy !== policy ||
    t.scenario !== scenario ||
    t.mode !== (seed === undefined ? "replay" : "computed") ||
    (seed !== undefined && seed !== t.seed)
  )
    throw Error("Inconsistent trace");
  return t;
}
export function series(
  values: number[],
  width: number,
  height: number,
  max: number,
) {
  return values
    .map((y, i) =>
      [
        (i * width) / Math.max(1, values.length - 1),
        height * (1 - y / max),
      ].join(","),
    )
    .join(" ");
}
