import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import {
  report,
  trace,
  match,
  series,
  pct,
  action,
  paired,
  replayUrl,
} from "../app/data";
import { Distribution } from "../app/Results";
import dashboard from "../public/release/report.json";
import sample from "../public/release/crossing-kalman.json";
import pairedSample from "../public/paired/crossing-paired1.json";

test("paired report and trace remain separate from historical results", () => {
  assert.equal(paired.synthetic.fresh.episodes, 80);
  assert.equal(
    paired.synthetic.fresh.policies.paired1.mbps.toFixed(2),
    "743.08",
  );
  assert.equal(
    paired.recorded.external.policies.learned.retention.toFixed(4),
    "0.9322",
  );
  assert.equal(
    match(trace.parse(pairedSample), "crossing", "paired1").frames.length,
    400,
  );
  assert.equal(
    replayUrl("crossing", "paired1"),
    "/paired/crossing-paired1.json",
  );
  assert.equal(
    replayUrl("crossing", "kalman"),
    "/release/crossing-kalman.json",
  );
});

test("actual payloads and source guards", () => {
  assert.equal(report.parse(dashboard).simulation.rows.length, 13);
  assert.equal(trace.parse(sample).frames.length, 400);
  for (const bad of [
    { source: "recorded" },
    { frames: [] },
    { scenario: "../secret" },
    { frames: [[1, 2]] },
  ])
    assert.equal(trace.safeParse({ ...sample, ...bad }).success, false);
  assert.throws(() => match(trace.parse(sample), "ring", "kalman"));
});
test("time series coordinates and units", () => {
  assert.equal(series([0, 50, 100], 200, 80, 100), "0,80 100,40 200,0");
  assert.equal(pct(0.0625), "6.25%");
  assert.equal(action(65), "Local probe");
});
test("action breakdown component", () => {
  const html = renderToStaticMarkup(
    <Distribution values={[0, 0.25, 0.75, 0]} />,
  );
  assert.match(html, /width:75%/);
  assert.match(html, /Direct 25.00%/);
});
