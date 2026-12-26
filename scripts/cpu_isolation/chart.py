"""Generate self-contained calibration diagnostics."""

import csv
import sys
from pathlib import Path

import plotly.graph_objects as go


def plot(folder):
    with (folder / "medians.csv").open(encoding="utf-8-sig") as f:
        stats = list(csv.DictReader(f))
    metrics = {
        "qps": "QPS",
        "p99_ms": "P99 延迟 (ms)",
        "avg_ms": "平均延迟 (ms)",
        "client_cpu_pct": "客户端 CPU (%)",
        "db_cpu_pct": "数据库 CPU (%)",
    }
    colors = ["#14689b", "#179177", "#cf5636"]
    engines = sorted({r["engine"] for r in stats})
    fig = go.Figure()
    for metric, label in metrics.items():
        for i, e in enumerate(engines):
            data = [r for r in stats if r["engine"] == e]
            x = [r["db"] + " + " + r["client"] for r in data]
            y = [float(r[metric]) for r in data]
            err = None
            if metric == "qps":
                err = dict(
                    type="data",
                    symmetric=False,
                    array=[float(r["qps_high"]) - v for r, v in zip(data, y)],
                    arrayminus=[v - float(r["qps_low"]) for r, v in zip(data, y)],
                )
            fig.add_trace(
                go.Bar(
                    name=e.upper(),
                    x=x,
                    y=y,
                    error_y=err,
                    visible=metric == "qps",
                    marker_color=colors[i % len(colors)],
                    customdata=[
                        [r["runs"], float(r["recall"]), float(r["client_cpu_pct"]), float(r["db_cpu_pct"])]
                        for r in data
                    ],
                    hovertemplate="%{x}<br>"
                    + label
                    + " %{y:,.2f}<br>召回率 %{customdata[1]:.4f}<br>客户端 %{customdata[2]:.1f}% · 数据库 %{customdata[3]:.1f}%<br>%{customdata[0]} 轮<extra>%{fullData.name}</extra>",
                )
            )
    buttons = [
        dict(
            label=label,
            method="update",
            args=[{"visible": [key == m for key in metrics for _ in engines]}, {"yaxis.title.text": label}],
        )
        for m, label in metrics.items()
    ]
    fig.update_layout(
        title="16 并发下的 CPU 分配对比",
        template="plotly_white",
        barmode="group",
        updatemenus=[dict(buttons=buttons, direction="down", x=1, y=1.16, xanchor="right")],
        height=605,
        margin=dict(t=115, b=120),
        legend=dict(orientation="h", x=0, y=1.12),
        xaxis_title="数据库物理核 + 客户端物理核",
        yaxis_title="QPS",
        yaxis_rangemode="tozero",
        annotations=[
            dict(
                text="Cohere "
                + stats[0].get("scale", "100k").upper()
                + " · 轮中位数 · QPS 误差线为最小值至最大值 · 12 + 2 对照组留空 2 个物理核",
                x=0.5,
                y=-0.23,
                showarrow=False,
                xref="paper",
                yref="paper",
            )
        ],
    )
    fig.write_html(folder / "cpu.html", include_plotlyjs=True, config={"displaylogo": False, "responsive": True})


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
