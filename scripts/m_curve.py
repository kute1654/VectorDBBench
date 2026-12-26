"""One series per database and ef_c. Exclude the standalone 16/200/100 baseline."""

from pathlib import Path
import csv, sys
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def render(src, dst, historical=False):
    data = {}
    levels = (100, 200) if historical else (128, 256)
    with src.open(encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            db = r.get("db") or r["engine"]
            if db not in ("ck", "ms", "pgvector", "qdrant", "milvus"):
                continue
            ec = int(r.get("ec") or r["ef_c"])
            if ec not in levels or int(r.get("ef") or r["ef_search"]) != 100:
                continue
            m = int(r["m"])
            if m not in (16, 32, 64):
                continue
            key = (r["scale"], db, ec)
            part = data.setdefault(key, {})
            if m in part:
                raise ValueError("duplicate M")
            part[m] = r
    if not historical and (len(data) != 20 or any(set(p) != {16, 32, 64} for p in data.values())):
        raise ValueError("incomplete curve")
    if not data:
        raise ValueError("empty")
    f = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=["100k · QPS", "1M · QPS", "100k · P99 延迟", "1M · P99 延迟"],
        vertical_spacing=0.2,
    )
    for db, color in zip(
        ("ck", "ms", "milvus", "qdrant", "pgvector"), ("#c53957", "#167ac6", "#11916a", "#7056ce", "#bb6507")
    ):
        for ec, dash, symbol in zip(levels, ("solid", "dash"), ("circle", "diamond")):
            for col, scale in enumerate(("100k", "1m"), 1):
                points = data.get((scale, db, ec), {})
                if not points:
                    continue
                keys = sorted(points)
                for row, field in enumerate(("qps", "p99_ms"), 1):
                    f.add_trace(
                        go.Scatter(
                            x=[float(points[k]["recall"]) for k in keys],
                            y=[float(points[k][field]) for k in keys],
                            mode="lines+markers",
                            name=f"{db} · ef_c={ec}",
                            line_dash=dash,
                            marker_symbol=symbol,
                            legendgroup=f"{db}_{ec}",
                            showlegend=(row, col) == (1, 1),
                            customdata=keys,
                            line_color=color,
                            marker_size=10,
                            hovertemplate="M=%{customdata}<br>Recall@10 %{x:.2%}<br>"
                            + field
                            + " %{y:,.2f}<extra>%{fullData.name}</extra>",
                        ),
                        row=row,
                        col=col,
                    )
    f.update_xaxes(title="Recall@10", tickformat=".1%")
    for row, name in [(1, "QPS"), (2, "P99 (ms)")]:
        f.update_yaxes(title=name, row=row)
    source = "历史预览，仅 M=16、32" if historical else "本轮三次测量中位数，M=16、32、64"
    f.update_layout(
        title="无过滤检索 · "
        + source
        + f"<br><sup>实线 ef_c={levels[0]}　虚线 ef_c={levels[1]}　ef_s=100　按 M 递增连接，悬停查看 M</sup>",
        height=840,
        template="plotly_white",
        margin=dict(t=115),
    )
    f.write_html(str(dst), include_plotlyjs=True, config={"displaylogo": False})


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]), "--history" in sys.argv)
