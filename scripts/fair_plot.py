"""Offline Plotly recall curves, aggregated only within matching protocols."""

import argparse
import csv
import json
from fair_summary import summary
from pathlib import Path

from plotly.offline import get_plotlyjs


def points(paths, include_short=False):
    results = summary(paths)
    rows = [
        dict(
            db=r["engine"] + (f" ({r['read_mode']})" if r.get("read_mode") else ""),
            scale=r["scale"],
            m=r["m"],
            ec=r["ef_c"],
            ef=r["ef_search"],
            k=r["k"],
            concurrency=r["concurrency"],
            n=r["n"],
            **{k: r[k] for k in ("recall", "qps", "p99_ms", "avg_ms", "underfill")},
        )
        for r in results
        if r["exp"] == 1 and (include_short or r["tier"] == "smoke" or r["eligible"])
    ]
    if not rows:
        raise ValueError("no experiment 1 data")
    return rows, results[0]["tier"]


def legacy(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            dict(
                db=r["数据库"],
                scale=r["规模"],
                m=int(r["M"]),
                ec=int(r["ef_c"]),
                ef=int(r["ef_s"]),
                n=int(r["轮数"]),
                recall=float(r["Recall"]),
                qps=float(r["QPS"]),
                p99_ms=float(r["P99ms"]),
                avg_ms=float(r["平均ms"]),
                underfill=None,
            )
            for r in csv.DictReader(f)
        ]


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>性能与召回率</title>
<style>body{font:16px system-ui;color:#162338;background:#f5f8fc;margin:3vw}main{background:white;border:1px solid #dae1ed;padding:2vw;border-radius:12px}select{font:inherit;padding:.45em;border-radius:5px;border:1px solid #bbc6d6;margin-right:1em}p{color:#536783}#plot{height:65vh;min-height:450px}h2{margin:0}</style>
<main><h2>性能与召回率</h2><p>__SOURCE__ · Cohere 768 · 无过滤</p>
<label>规模 <select id="scale"></select></label>
<label>纵轴 <select id="metric"><option value="qps">QPS</option><option value="p99_ms">P99 延迟 (ms)</option></select></label>
<label>构建参数 <select id="build"></select></label>
<label>并发 <select id="concurrency"></select></label>
<label>Top-K <select id="topk"></select></label>
<div id="plot"></div><p>悬停查看参数，点击图例开关系列，拖动下方滑块缩放。孤立点仅有一个实测配置。</p></main>
<script>__PLOTLY__</script>
<script>
const legacy=__LEGACY__,data=__DATA__, byId=id=>document.getElementById(id);
const scale=byId('scale'), metric=byId('metric'), build=byId('build');
const concurrency=byId('concurrency'), topk=byId('topk');
for(const s of new Set(data.map(d=>d.scale)))scale.add(new Option(s.toUpperCase(),s));
for(const c of new Set(data.map(d=>d.concurrency??16)))concurrency.add(new Option(c,c));
for(const k of new Set(data.map(d=>d.k??10)))topk.add(new Option(k,k));
function options(){
 build.length=0;build.add(new Option('全部实测点','all'));
 const names=new Set(data.filter(d=>d.scale===scale.value&&d.m).map(d=>d.m+'/'+d.ec));
 for(const name of names)build.add(new Option('M / ef_c = '+name,name));
 draw()
}
function draw(){
 const groups=new Map();
 for(const d of data){
  if(d.scale!==scale.value|| (build.value!=='all' && build.value!==d.m+'/'+d.ec && d.m)) continue;
  if((d.concurrency??16)!==Number(concurrency.value)||(d.k??10)!==Number(topk.value)) continue;
  const key=legacy ? d.db+' · ef_c '+d.ec : d.db+(d.m?' · '+d.m+'/'+d.ec:' · 托管');
  if(!groups.has(key))groups.set(key,[]);
  groups.get(key).push(d);
 }
 const series=Array.from(groups,([name,items])=>{
  items.sort((a,b)=>a.recall-b.recall);
  return {name,x:items.map(d=>d.recall),y:items.map(d=>d[metric.value]),mode:'lines+markers',
    text:items.map(d=>'M = '+(d.m??'托管')+' · ef_search = '+(d.ef??'托管')+' · n = '+d.n),
    hovertemplate:'召回率 %{x:.4f}<br>%{y:,.3f}<br>%{text}<extra>%{fullData.name}</extra>'}
 });
 Plotly.react('plot',series,{legend:{orientation:'h',y:1.04,yanchor:'bottom'},margin:{t:50,l:85,r:30,b:65},
 xaxis:{title:{text:'召回率'},rangeslider:{visible:true,thickness:.08}},yaxis:{title:{text:metric.selectedOptions[0].text},rangemode:'tozero'}},{responsive:true,displaylogo:false});
}
scale.onchange=options;metric.onchange=build.onchange=concurrency.onchange=topk.onchange=draw;options()
</script></html>"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--include-short", action="store_true")
    a = p.parse_args()
    rows, label = (
        (legacy(a.inputs[0]), "历史记录 · 轮均值 · 环境未对齐")
        if a.legacy else points(a.inputs, include_short=a.include_short)
    )
    if not a.legacy:
        label += " · 各轮中位数"
    a.out.write_text(
        HTML.replace("__LEGACY__", json.dumps(a.legacy))
        .replace("__SOURCE__", label)
        .replace("__DATA__", json.dumps(rows))
        .replace("__PLOTLY__", get_plotlyjs())
    )
    with a.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
