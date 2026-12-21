"""Headless, single-episode diagnostic figure."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from beamrl.config import Scenario


def plot_episode(path: Path, config: Scenario, rows: list[dict], run: dict, events: list) -> None:
    navy, blue, teal, red = "#152e4a", "#2464bd", "#008076", "#c14331"
    fig = Figure(figsize=(11, 11), layout="constrained")
    route, beams, signal, rate = fig.subplots(4, 1, gridspec_kw={"height_ratios": [1.15, 1, 1, 1]})
    fig.suptitle(
        f"BeamRL   /   Simulated {run['scenario']}   ·   {run['policy']}   ·   seed {run['seed']}",
        fontsize=17,
        color=navy,
        fontweight="bold",
    )

    def values(key):
        return np.array([row[key] for row in rows])

    x, y, t = values("x_m"), values("y_m"), values("time_s")
    route.plot(x, y, color=blue, lw=2)
    route.scatter(x[0], y[0], color=teal, label="Start", zorder=4)
    route.scatter(x[-1], y[-1], color=blue, marker=">", label="Last decision", zorder=4)
    route.scatter(*config.road.rsu_m, color=navy, marker="^", s=90, label="RSU")
    route.set(xlabel="East (m)", ylabel="North (m)")
    route.set_aspect("equal", adjustable="datalim")
    route.legend(frameon=False, ncols=3, loc="upper left")
    beams.step(t, values("oracle_beam"), where="post", color=teal, lw=2.5, label="Offline best")
    beams.step(t, values("beam"), where="post", color=navy, lw=1.4, label="Active")
    beams.set_ylabel("Receive beam")
    beams.yaxis.set_major_locator(MaxNLocator(integer=True))
    signal.plot(t, values("snr_db"), color=blue, lw=1.4, label="Selected SNR")
    signal.axhline(config.control.outage_db, color=red, ls="--", label="Outage threshold")
    signal.set_ylabel("SNR (dB)")
    rate.plot(t, values("effective_se"), color=teal, lw=1.5, label="Effective spectral efficiency")
    rate.set(xlabel="Decision time (s)", ylabel="bit/s/Hz")
    marked = False
    for i, event in enumerate(events):
        end = event["end_exclusive_s"]
        for ax in (beams, signal, rate):
            ax.axvspan(
                event["start_s"],
                end,
                color=red,
                alpha=0.14,
                label="Blockage" if ax is beams and i == 0 else None,
            )
        if event["recovery_s"] is not None:
            time = end + event["recovery_s"]
            j = round(time / config.dt_s)
            signal.scatter(
                time,
                rows[j]["snr_db"],
                color=navy,
                marker="D",
                zorder=5,
                label=None if marked else "Recovered",
            )
            marked = True
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
        if ax is not route:
            ax.set_xlim(0, t[-1] + config.dt_s)
            ax.legend(frameon=True, ncols=3, loc="best", fontsize=9)
    fig.savefig(path, dpi=140)
