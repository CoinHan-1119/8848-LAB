# -*- coding: utf-8 -*-
"""V1.0-K1a-V0a-Z1c-M0a：上穿 84 且第 3 根红柱，加「前 10 个交易日无涨停」
两个涨停口径并列：库内 limit_up 字段 / 板块阈值（主板 9.8%、双创 19.8%）
口径：T+1 开盘买，第 1/3/5 个交易日开盘卖，成本 0.288%
输出 k1a.csv 与 charts/Z1c_vs_Z1cK1a.svg
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, HOLDS, COST, BOARD_THR   # noqa: E402

LABEL = {'Z1c': 'Z1c', 'Z1cK1a': 'Z1cK1a', 'Z1cK1a_thr': 'Z1cK1a_thr'}
GROUPS = list(LABEL)


def svg(df, path):
    W, H = 760, 380
    pad_l, pad_r, pad_t, pad_b = 62, 130, 46, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    hs = HOLDS
    vals = df['net_mean'].values
    vmin, vmax = min(0.0, vals.min()), max(0.0, vals.max())
    rng = vmax - vmin or 1
    scale = lambda v: pad_t + ph - (v - vmin) / rng * ph
    gw = pw / len(hs)
    bw = gw * 0.24
    colors = {'Z1c': '#9aa4b2', 'Z1cK1a': '#1f6feb', 'Z1cK1a_thr': '#e8833a'}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{pad_l}" y="26" font-size="15" fill="#111">前 10 日无涨停 · 净收益（扣 0.288%）</text>']
    # 轴
    out.append(f'<line x1="{pad_l}" y1="{scale(0):.1f}" x2="{pad_l+pw}" y2="{scale(0):.1f}" stroke="#c9d1d9"/>')
    for t in (vmin, (vmin + vmax) / 2, vmax):
        y = scale(t)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" '
                   f'stroke="#eef1f4" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" font-size="11" fill="#57606a" '
                   f'text-anchor="end">{t:.2f}%</text>')
    for i, h in enumerate(hs):
        cx = pad_l + gw * (i + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{H-22}" font-size="12" fill="#24292f" '
                   f'text-anchor="middle">持 {h} 日</text>')
        for j, g in enumerate(GROUPS):
            v = float(df[(df.group == g) & (df.horizon == h)]['net_mean'].iloc[0])
            x = cx + (j - 1) * bw - bw / 2
            y0, y1 = scale(0), scale(v)
            top, hh = min(y0, y1), abs(y1 - y0)
            out.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{bw-3:.1f}" height="{hh:.1f}" '
                       f'fill="{colors[g]}" rx="1.5"/>')
            out.append(f'<text x="{x+(bw-3)/2:.1f}" y="{top-5:.1f}" font-size="9.5" '
                       f'fill="#24292f" text-anchor="middle">{v:+.3f}</text>')
    for j, g in enumerate(GROUPS):
        y = 300 + 0
        lx = pad_l + pw + 14
        ly = pad_t + 16 + j * 20
        out.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="10" fill="{colors[g]}" rx="1.5"/>')
        out.append(f'<text x="{lx+16}" y="{ly+1}" font-size="11" fill="#24292f">{LABEL[g]}</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


def main():
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    buf = {k: {h: [] for h in HOLDS} for k in GROUPS}
    with Pool(5) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is None:
                continue
            for key in GROUPS:
                mask, out = res[key]
                for h in HOLDS:
                    sel = mask & out[f'v{h}']
                    buf[key][h].append(out[h][sel].astype(np.float32))

    rows = []
    for key in GROUPS:
        for h in HOLDS:
            s = np.concatenate(buf[key][h]).astype(float)
            rows.append({'group': key, 'horizon': h, 'n': len(s),
                         'win_rate': round(100 * (s > 0).mean(), 2),
                         'gross_mean': round(s.mean(), 4),
                         'net_mean': round(s.mean() - COST, 4),
                         'median': round(float(np.median(s)), 4)})
    df = pd.DataFrame(rows, columns=['group', 'horizon', 'n', 'win_rate',
                                     'gross_mean', 'net_mean', 'median'])
    print(df.to_string(index=False))
    df.to_csv('k1a.csv', index=False, encoding='utf-8')

    base = df[df.group == 'Z1c']
    for g in ('Z1cK1a', 'Z1cK1a_thr'):
        sub = df[df.group == g]
        for h in HOLDS:
            b = float(base[base.horizon == h]['n'].iloc[0])
            n = float(sub[sub.horizon == h]['n'].iloc[0])
            print(f'{g} 持{h}日 保留 {100*n/b:.1f}%')
    os.makedirs('../charts', exist_ok=True)
    svg(df, '../charts/Z1c_vs_Z1cK1a.svg')
    print('svg 写出')


if __name__ == '__main__':
    main()
