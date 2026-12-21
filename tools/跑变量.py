# -*- coding: utf-8 -*-
"""本地变量测试命令行（V1.0）——只包一层，引擎用同目录的 run_baseline_ablation.one_stock
用法:
  python tools/跑变量.py --var k_cap    --range 1:20
  python tools/跑变量.py --var k_window --range 10,20,40,60
  python tools/跑变量.py --var z_bar    --range 1:8
可选: --db <数据目录>  --out <输出目录>
输出: <out>/<var>.csv 与 <out>/<var>.svg，全部持 3 个交易日、成本 0.288%
"""
import argparse
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

USAGE = """跑变量.py —— 本地变量测试工具（V1.0）。不预设变量清单，跑什么由你指定。

  python tools/跑变量.py --var k_cap    --range 1:20        # 信号日涨幅上限
  python tools/跑变量.py --var k_window --range 10,20,40,60 # 前 N 日无涨停
  python tools/跑变量.py --var z_bar    --range 1:8         # 买第几根红柱
  python tools/跑变量.py --var pct_bin  --range 1           # 按信号日涨幅分箱（每 1% 一箱）
  python tools/跑变量.py --expr "pct <= 3 and body <= 5"    # 自填表达式
  其它参数：--base z1ck1f|z1c（默认 z1ck1f） --db 数据目录 --out 输出目录

表达式可用列（每行一个信号，持 3 个交易日）：
  pct   信号日涨幅%（收/昨收−1）      body  实体%（|收−开|/开）
  brick 砖柱值                        gen   该根是绿转红后第几根
  cap   流通市值（亿元）              lu10/lu20/lu40/lu60  前 N 日有涨停为 True
  ret   该笔毛收益%（已按 T+1 开盘买、第 3 日开盘卖算好）

不带参数时什么也不跑。输出 结果/<var>.csv 与 .svg。"""



def parse_range(text, default):
    if not text:
        return default
    text = text.strip()
    if ':' in text:
        a, b = text.split(':')
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.replace('，', ',').split(',') if x.strip()]


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--var', default=None, choices=['k_cap', 'k_window', 'z_bar', 'pct_bin'])
    ap.add_argument('--expr', default=None, help='自填过滤表达式，如 "pct <= 3 and body <= 5"')
    ap.add_argument('--base', default='z1ck1f', choices=['z1ck1f', 'z1c'])
    ap.add_argument('--range', dest='rng', default=None)
    ap.add_argument('--db', default=None, help='A股回测数据库_V1.2 的路径')
    ap.add_argument('--out', default='结果')
    ap.add_argument('-h', '--help', action='store_true')
    a = ap.parse_args()
    if a.help or (not a.var and not a.expr):
        print(USAGE)
        return
    if a.db:
        os.environ['FS_DB'] = a.db

    import numpy as np
    import pandas as pd
    from brick_lib import DB, load_calendar
    from run_baseline_ablation import one_stock, COST, BOARD_THR

    print('数据目录:', DB)
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    res_all = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is not None:
                res_all.append(res)
    print('股票数:', len(res_all))

    def stat(ret):
        s = np.asarray(ret, dtype=float) - COST
        s = s[np.isfinite(s)]
        if len(s) == 0:
            return dict(n=0, win_rate=0, gross_mean=0, net_mean=0, median=0)
        return dict(n=len(s), win_rate=round(100 * (s > 0).mean(), 2),
                    gross_mean=round(float(s.mean() + COST), 4),
                    net_mean=round(float(s.mean()), 4),
                    median=round(float(np.median(s)), 4))

    rows, xs = [], []
    if a.var == 'pct_bin':
        step = parse_range(a.rng, [1])[0]
        key = 'Z1cK1f' if a.base == 'z1ck1f' else 'Z1c'
        R, P = [], []
        for r in res_all:
            m, o = r[key]
            sel = m & o['v3']
            if sel.any():
                R.append(o[3][sel])
                P.append(o['pctA'][sel] * 100)
        R, P = np.concatenate(R), np.concatenate(P)
        ok = np.isfinite(R) & np.isfinite(P)
        R, P = R[ok], P[ok]
        edges = list(range(0, 21, step))            # 0,step,...,20
        idx = np.searchsorted(np.array(edges), P, side='left')   # ≤0→0, (0,step]→1, ...
        brow = []
        for k in range(len(edges) + 1):
            lo = float('-inf') if k == 0 else edges[k - 1]
            hi = float('inf') if k == len(edges) else edges[k]
            s = stat(R[idx == k])
            brow.append(dict(bin_low=lo, bin_high=hi, **s))
        df = pd.DataFrame(brow)[['bin_low', 'bin_high', 'n', 'win_rate',
                                 'gross_mean', 'net_mean', 'median']]
        os.makedirs(a.out, exist_ok=True)
        csv_path = os.path.join(a.out, 'pct_bin.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(df.to_string(index=False))
        svg_path = os.path.join(a.out, 'pct_bin.svg')
        draw_bins(df, svg_path)
        print('已输出:', csv_path, svg_path)
        return
    if a.expr:
        key = 'Z1cK1f' if a.base == 'z1ck1f' else 'Z1c'
        parts = []
        for r in res_all:
            m, o = r[key]
            sel = m & o['v3']
            if not sel.any():
                continue
            parts.append(pd.DataFrame({
                'code': r['dates'][sel], 'pct': o['pctA'][sel] * 100,
                'body': o['bodyB'][sel] * 100, 'brick': o['brick'][sel],
                'gen': o['gen'][sel], 'cap': o['cap'][sel] / 1e8,
                'lu10': o['lu10'][sel], 'lu20': o['lu20'][sel],
                'lu40': o['lu40'][sel], 'lu60': o['lu60'][sel],
                'ret': o[3][sel]}))
        d0 = pd.concat(parts, ignore_index=True)
        try:
            hit = d0.eval(a.expr)
        except Exception as e:
            print('表达式出错:', e)
            return
        s = stat(d0.loc[hit, 'ret'])
        print('基准:', key, '筛前', len(d0), '筛后', s['n'])
        rows = [dict(group=a.expr, **s)]
        cols = ['group', 'n', 'win_rate', 'gross_mean', 'net_mean', 'median']
        df = pd.DataFrame(rows)[cols]
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, 'expr.csv')
        df.to_csv(p, index=False, encoding='utf-8')
        print(df.to_string(index=False))
        print('已输出:', p)
        return
    if a.var == 'z_bar':
        bars = parse_range(a.rng, list(range(1, 9)))
        for n in bars:
            key = f'Z1{chr(96 + n)}'
            v = np.concatenate([r[key][1][3][r[key][0] & r[key][1]['v3']] for r in res_all])
            d = stat(v)
            rows.append(dict(group=key, bar=n, **d))
            xs.append(n)
        cols = ['group', 'bar', 'n', 'win_rate', 'gross_mean', 'net_mean', 'median']
        xlab, xcol = '上穿 84 那一根是第几根红柱', 'bar'
    elif a.var == 'k_window':
        wins = parse_range(a.rng, [10, 20, 40, 60])
        keymap = {10: 'Z1cK1b', 20: 'Z1cK1c', 40: 'Z1cK1d', 60: 'Z1cK1f'}
        base = np.concatenate([r['Z1c'][1][3][r['Z1c'][0] & r['Z1c'][1]['v3']] for r in res_all])
        rows.append(dict(group='Z1c', window=0, **stat(base)))
        xs.append(0)
        for w in wins:
            if w not in keymap:
                continue
            v = np.concatenate([r[keymap[w]][1][3][r[keymap[w]][0] & r[keymap[w]][1]['v3']]
                                for r in res_all])
            rows.append(dict(group=keymap[w], window=w, **stat(v)))
            xs.append(w)
        cols = ['group', 'window', 'n', 'win_rate', 'gross_mean', 'net_mean', 'median']
        xlab, xcol = '前 N 个交易日无涨停（0＝不过滤）', 'window'
    else:
        caps = parse_range(a.rng, list(range(1, 21)))
        R, A, B = [], [], []
        for r in res_all:
            m, o = r['Z1cK1f']
            sel = m & o['v3']
            if sel.any():
                R.append(o[3][sel])
                A.append(o['pctA'][sel] * 100)
                B.append(o['bodyB'][sel] * 100)
        R, A, B = np.concatenate(R), np.concatenate(A), np.concatenate(B)
        ok = np.isfinite(R) & np.isfinite(A) & np.isfinite(B)
        R, A, B = R[ok], A[ok], B[ok]
        for tag, x in (('A', A), ('B', B)):
            for c in caps:
                rows.append(dict(def_=tag, cap=c, **stat(R[x <= c])))
        rows = [{('def' if k == 'def_' else k): v_ for k, v_ in d.items()} for d in rows]
        cols = ['def', 'cap', 'n', 'win_rate', 'gross_mean', 'net_mean', 'median']
        xlab, xcol = '信号日涨幅上限（≤ 该值才买），A=涨幅 B=实体', 'cap'

    df = pd.DataFrame(rows)[cols]
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, f'{a.var}.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(df.to_string(index=False))
    svg_path = os.path.join(a.out, f'{a.var}.svg')
    draw(df, xcol, xlab, svg_path, a.var)
    print('已输出:', csv_path, svg_path)


def draw_bins(df, path):
    W, H = 820, 380
    pl, pr, pt, pb = 64, 24, 46, 64
    pw, ph = W - pl - pr, H - pt - pb
    vals = df['net_mean'].values
    vmin, vmax = min(0.0, vals.min()), max(1e-6, vals.max())
    rng = (vmax - vmin) or 1
    gw = pw / len(df)
    bw = gw * 0.72
    sy = lambda v: pt + ph - (v - vmin) / rng * ph
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{pl}" y="24" font-size="14" fill="#111">pct_bin · 持 3 日每笔净收益（扣 0.288%）</text>']
    for v in (vmin, vmax):
        out.append(f'<line x1="{pl}" y1="{sy(v):.1f}" x2="{pl+pw}" y2="{sy(v):.1f}" stroke="#e6eaef" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pl-8}" y="{sy(v)+4:.1f}" font-size="10.5" fill="#57606a" text-anchor="end">{v:.2f}%</text>')
    out.append(f'<line x1="{pl}" y1="{sy(0):.1f}" x2="{pl+pw}" y2="{sy(0):.1f}" stroke="#c9d1d9"/>')
    for i, r in enumerate(df.itertuples()):
        cx = pl + gw * (i + 0.5)
        y0, y1 = sy(0), sy(r.net_mean)
        top, hh = min(y0, y1), abs(y1 - y0)
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hh:.1f}" '
                   f'fill="#1f6feb" rx="1.5"/>')
        lab = '≤0' if i == 0 else ('>20' if i == len(df) - 1 else f'{int(r.bin_low)}')
        out.append(f'<text x="{cx:.1f}" y="{H-pb+16:.1f}" font-size="9.5" fill="#57606a" '
                   f'text-anchor="middle">{lab}</text>')
        out.append(f'<text x="{cx:.1f}" y="{H-pb+30:.1f}" font-size="9" fill="#8a94a0" '
                   f'text-anchor="middle">{r.n//1000}k</text>')
    out.append(f'<text x="{pl+pw/2:.1f}" y="{H-12}" font-size="10.5" fill="#57606a" '
               f'text-anchor="middle">信号日涨幅区间（%）</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


def draw(df, xcol, xlab, path, title):
    W, H = 740, 380
    pl, pr, pt, pb = 64, 24, 46, 58
    pw, ph = W - pl - pr, H - pt - pb
    gcol = 'def' if 'def' in df.columns else 'group'
    series = [(k, g.sort_values(xcol)) for k, g in df.groupby(gcol)]
    allv = df['net_mean'].values
    vmin, vmax = min(0.0, allv.min()), max(1e-6, allv.max())
    rng = (vmax - vmin) or 1
    xs = sorted(df[xcol].unique())
    sx = lambda x: pl + (xs.index(x) / max(1, len(xs) - 1)) * pw
    sy = lambda v: pt + ph - (v - vmin) / rng * ph
    colors = ['#1f6feb', '#e8833a', '#2f9e44']
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{pl}" y="24" font-size="14" fill="#111">{title} · 持 3 日每笔净收益</text>']
    for v in (vmin, vmax):
        out.append(f'<line x1="{pl}" y1="{sy(v):.1f}" x2="{pl+pw}" y2="{sy(v):.1f}" stroke="#e6eaef" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pl-8}" y="{sy(v)+4:.1f}" font-size="10.5" fill="#57606a" text-anchor="end">{v:.2f}%</text>')
    out.append(f'<line x1="{pl}" y1="{sy(0):.1f}" x2="{pl+pw}" y2="{sy(0):.1f}" stroke="#c9d1d9"/>')
    for i, (name, g) in enumerate(series):
        col = colors[i % 3]
        pts = ' '.join(f'{sx(r[xcol]):.1f},{sy(r["net_mean"]):.1f}' for _, r in g.iterrows())
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        for _, r in g.iterrows():
            out.append(f'<circle cx="{sx(r[xcol]):.1f}" cy="{sy(r["net_mean"]):.1f}" r="2.4" fill="{col}"/>')
        out.append(f'<text x="{pl+pw-4}" y="{pt+14+i*16:.1f}" font-size="10.5" fill="{col}" '
                   f'text-anchor="end">{name}</text>')
    for x in xs:
        out.append(f'<text x="{sx(x):.1f}" y="{H-pb+18:.1f}" font-size="10" fill="#57606a" text-anchor="middle">{x}</text>')
    out.append(f'<text x="{pl+pw/2:.1f}" y="{H-12}" font-size="10.5" fill="#57606a" text-anchor="middle">{xlab}</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


if __name__ == '__main__':
    main()
