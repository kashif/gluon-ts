# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Shared Matplotlib styling for the causal forecasting examples."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

INK = "#172D43"
GRAY = "#56697A"
BLUE = "#1460AE"
ORANGE = "#BE500D"
TEAL = "#00796C"


def panels(title, subtitle, note):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    fig.subplots_adjust(
        left=0.085,
        right=0.97,
        top=0.806,
        bottom=0.118,
        wspace=0.26,
        hspace=0.72,
    )
    fig.text(0.04, 0.945, title, color=INK, fontsize=21, weight="bold")
    fig.text(0.04, 0.905, subtitle, color=GRAY, fontsize=12)
    fig.text(0.04, 0.029, note, color=GRAY, fontsize=10.5)
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BAC8D2")
        ax.tick_params(colors=GRAY, length=0, pad=6, labelsize=10.5)
        ax.grid(axis="y", color="#DFE7EC", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.label.set_color(GRAY)
        ax.yaxis.label.set_color(GRAY)
        ax.margins(x=0.03, y=0.12)
    return fig, axes.flat


def heading(ax, question, detail):
    ax.text(
        0,
        1.19,
        question,
        transform=ax.transAxes,
        fontsize=13,
        color=INK,
        weight="bold",
    )
    ax.text(
        0, 1.055, detail, transform=ax.transAxes, fontsize=10.5, color=GRAY
    )


def legend(ax, columns=2, loc="best"):
    if loc == "best":
        # Reserve space above the data, including peaks and interval bands.
        bottom, top = ax.get_ylim()
        rows = -(-len(ax.get_legend_handles_labels()[0]) // columns)
        ax.set_ylim(bottom, top + 0.15 * rows * (top - bottom))
        loc = "upper center"
    ax.legend(
        loc=loc,
        ncol=columns,
        fontsize=9.5,
        labelcolor=INK,
        columnspacing=1.1,
        handlelength=1.8,
        borderpad=0.45,
        framealpha=0.94,
        edgecolor="none",
    )


def band(ax, steps, samples, color, label):
    low, median, high = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(steps, low, high, color=color, alpha=0.13, linewidth=0)
    ax.plot(steps, median, color=color, lw=2.5, label=label)


def event_paths(ax, observed, intervention, counterfactual):
    """Compare a forecast from history with a replay of one observed event."""
    steps = np.arange(1, len(observed) + 1)
    band(ax, steps, intervention.samples, ORANGE, "From history")
    ax.plot(steps, observed, color=INK, lw=2, marker=".", label="Observed")
    ax.plot(
        steps,
        counterfactual.median,
        color=TEAL,
        lw=2.5,
        linestyle="--",
        label="With event data",
    )
    legend(ax, columns=3)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
