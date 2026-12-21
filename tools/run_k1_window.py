# -*- coding: utf-8 -*-
"""Z1c 加「前 N 个交易日无涨停」（库内 limit_up），N = 10/20/40/60，只比持 3 日
口径：T+1 开盘买，第 3 个交易日开盘卖，成本 0.288%
输出 k1_window.csv 与 charts/Z1c_k1_window.svg
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, COST, BOARD_THR   # noqa: E402

H = 3
GROUPS = [('Z1c', '不加过滤', 'Z1c'),
          ('Z1cK1b', '前 10 日无涨停', 'Z1cK1b'),
          ('Z1cK1c', '前 20 日无涨停', 'Z1cK1c'),
          ('Z1cK1d', '前 40 日无涨停', 'Z1cK1d'),
          ('Z1cK1f', '前 60 日无涨停', 'Z1cK1f')]
KEYS = [g[0] for g in GROUPS]


def svg(df, path):
    W, Hh = 780, 400
    pl, pr, pt, pb = 62, 24, 48, 86
    pw, ph = W - pl - pr, Hh - pt - pb
    vals = df['net_mean'].values
    vmin, vmax = min(0.0, vals.min()), max(0.0, vals.max())
    rng = (vmax - vmin) or 1
    sc = lambda v: pt + ph - (v - vmin) / rng * ph
    gw = pw / len(df)
    bw = gw * 0.52
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" viewBox="0 0 {W} {Hh}" '
           f'font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{Hh}" fill="#ffffff"/>',
           f'<text x="{pl}" y="26" font-size="15" fill="#111">持 3 日净收益（扣 0.288%）· 前 N 日无涨停</text>']
    for t in (vmin, (vmin + vmax) / 2, vmax):
        y = sc(t)
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#eef1f4" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pl-8}" y="{y+4:.1f}" font-size="11" fill="#57606a" text-anchor="end">{t:.2f}%</text>')
    out.append(f'<line x1="{pl}" y1="{sc(0):.1f}" x2="{pl+pw}" y2="{sc(0):.1f}" stroke="#c9d1d9"/>')
    for i, row in enumerate(df.itertuples()):
        cx = pl + gw * (i + 0.5)
        thin = row.n < 20000
        color = '#a8d5a2' if thin else '#1f6feb'
        y0, y1 = sc(0), sc(row.net_mean)
        top, hh = min(y0, y1), abs(y1 - y0)
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{color}" rx="2"/>')
        out.append(f'<text x="{cx:.1f}" y="{top-6:.1f}" font-size="11" fill="#24292f" '
                   f'text-anchor="middle">{row.net_mean:+.4f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{Hh-pb+22:.1f}" font-size="11.5" fill="#24292f" '
                   f'text-anchor="middle">{row.label}</text>')
        out.append(f'<text x="{cx:.1f}" y="{Hh-pb+40:.1f}" font-size="10.5" fill="#57606a" '
                   f'text-anchor="middle">n={row.n:,}</text>')
        if thin:
            out.append(f'<text x="{cx:.1f}" y="{Hh-pb+56:.1f}" font-size="10" fill="#2f7d32" '
                       f'text-anchor="middle">样本薄</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


def main():
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    buf = {k: [] for k in KEYS}
    with Pool(5) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is None:
                continue
            for k in KEYS:
                mask, out = res[k]
                buf[k].append(out[H][mask & out[f'v{H}']].astype(np.float32))

    rows = []
    for k, lab, _ in GROUPS:
        s = np.concatenate(buf[k]).astype(float)
        rows.append({'group': k, 'horizon': H, 'n': len(s),
                     'win_rate': round(100 * (s > 0).mean(), 2),
                     'gross_mean': round(s.mean(), 4),
                     'net_mean': round(s.mean() - COST, 4),
                     'median': round(float(np.median(s)), 4)})
    df = pd.DataFrame(rows, columns=['group', 'horizon', 'n', 'win_rate',
                                     'gross_mean', 'net_mean', 'median'])
    print(df.to_string(index=False))
    df.to_csv('k1_window.csv', index=False, encoding='utf-8')
    os.makedirs('../charts', exist_ok=True)
    lab = df.copy()
    lab['label'] = [g[1] for g in GROUPS]
    svg(lab, '../charts/Z1c_k1_window.svg')
    print('svg 写出')


if __name__ == '__main__':
    main()
