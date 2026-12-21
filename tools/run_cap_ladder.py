# -*- coding: utf-8 -*-
"""信号日涨幅上限 1%~20% 共 20 档（<=阈值才买），基准 Z1cK1f，持 3 日
A = 收盘/昨收−1；B = |收−开|/开
输出 cap_ladder.csv 与 charts/cap_ladder.svg
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, COST, BOARD_THR   # noqa: E402

CAPS = list(range(1, 21))


def main():
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    R, A, B = [], [], []
    with Pool(5) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is None:
                continue
            mask, out = res['Z1cK1f']
            sel = mask & out['v3']
            if not sel.any():
                continue
            R.append(out[3][sel].astype(float))
            A.append(out['pctA'][sel].astype(float))
            B.append(out['bodyB'][sel].astype(float))
    r = np.concatenate(R)          # out[3] 已是百分数
    a = np.concatenate(A) * 100
    b = np.concatenate(B) * 100
    keep = np.isfinite(r) & np.isfinite(a) & np.isfinite(b)
    r, a, b = r[keep], a[keep], b[keep]
    net = r - COST
    print('样本', len(r), '全样本毛均值 %.4f 净 %.4f 胜率 %.2f' % (r.mean(), net.mean(), 100 * (net > 0).mean()))

    rows = []
    for tag, x in (('A', a), ('B', b)):
        for c in CAPS:
            s = net[x <= c]
            rows.append({'def': tag, 'cap': c, 'n': len(s),
                         'win_rate': round(100 * (s > 0).mean(), 2),
                         'gross_mean': round(float((s + COST).mean()), 4),
                         'net_mean': round(float(s.mean()), 4),
                         'median': round(float(np.median(s)), 4)})
    df = pd.DataFrame(rows, columns=['def', 'cap', 'n', 'win_rate', 'gross_mean', 'net_mean', 'median'])
    print(df.to_string(index=False))
    df.to_csv('cap_ladder.csv', index=False, encoding='utf-8')
    os.makedirs('../charts', exist_ok=True)
    svg(df, '../charts/cap_ladder.svg')
    print('svg 写出')


def svg(df, path):
    W, H = 760, 400
    pl, pr, pt, pb = 64, 96, 48, 62
    pw, ph = W - pl - pr, H - pt - pb
    ys = df['net_mean'].values
    vmin, vmax = min(0.0, ys.min()), max(0.0, ys.max())
    rng = (vmax - vmin) or 1
    sx = lambda c: pl + (c - 1) / 19 * pw
    sy = lambda v: pt + ph - (v - vmin) / rng * ph
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{pl}" y="26" font-size="15" fill="#111">持 3 日每笔净收益 · 信号日涨幅上限</text>']
    for v in (vmin, 0, vmax):
        out.append(f'<line x1="{pl}" y1="{sy(v):.1f}" x2="{pl+pw}" y2="{sy(v):.1f}" stroke="#e6eaef" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pl-8}" y="{sy(v)+4:.1f}" font-size="11" fill="#57606a" text-anchor="end">{v:.2f}%</text>')
    for c in (1, 5, 10, 15, 20):
        out.append(f'<text x="{sx(c):.1f}" y="{H-pb+20:.1f}" font-size="11" fill="#57606a" text-anchor="middle">{c}%</text>')
    out.append(f'<text x="{pl+pw/2:.1f}" y="{H-14}" font-size="11" fill="#57606a" text-anchor="middle">上限（≤该值才买）</text>')
    colors = {'A': '#1f6feb', 'B': '#e8833a'}
    names = {'A': 'A 当日涨幅', 'B': 'B 实体高度'}
    best = {}
    for tag in ('A', 'B'):
        d = df[df['def'] == tag].sort_values('cap')
        pts = ' '.join(f'{sx(r.cap):.1f},{sy(r.net_mean):.1f}' for r in d.itertuples())
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colors[tag]}" stroke-width="2"/>')
        for r in d.itertuples():
            out.append(f'<circle cx="{sx(r.cap):.1f}" cy="{sy(r.net_mean):.1f}" r="2.6" fill="{colors[tag]}"/>')
        i = d['net_mean'].idxmax()
        row = d.loc[i]
        best[tag] = row
        out.append(f'<circle cx="{sx(row.cap):.1f}" cy="{sy(row.net_mean):.1f}" r="5" fill="none" '
                   f'stroke="{colors[tag]}" stroke-width="2"/>')
        out.append(f'<text x="{sx(row.cap):.1f}" y="{sy(row.net_mean)-10:.1f}" font-size="10" '
                   f'fill="{colors[tag]}" text-anchor="middle">{row.cap}% {row.net_mean:+.3f}</text>')
    for i, tag in enumerate(('A', 'B')):
        lx, ly = pl + pw + 14, pt + 14 + i * 34
        out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+16}" y2="{ly}" stroke="{colors[tag]}" stroke-width="2"/>')
        out.append(f'<text x="{lx+22}" y="{ly+4}" font-size="11" fill="#24292f">{names[tag]}</text>')
        out.append(f'<text x="{lx+22}" y="{ly+19}" font-size="10" fill="#57606a">n={int(best[tag].n):,}</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


if __name__ == '__main__':
    main()
