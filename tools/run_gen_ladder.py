# -*- coding: utf-8 -*-
"""砖形图买第几根：上穿 84 那一根正好是绿转红后的第 N 根（N=1..8），Z0 为任意根基准
口径：K0/V0/M0，T+1 开盘买，第 1/3/5 个交易日开盘卖，成本 0.288%
输出 gen_ladder.csv，列 group,horizon,n,win_rate,gross_mean,net_mean,median
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, HOLDS, COST, BOARD_THR   # noqa: E402

GROUPS = ['Z0'] + ['Z1' + chr(96 + k) for k in range(1, 9)]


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
    tot = df[df.horizon == 5]['n'].sum() - df[(df.horizon == 5) & (df.group == 'Z0')]['n'].iloc[0]
    z0 = int(df[(df.horizon == 5) & (df.group == 'Z0')]['n'].iloc[0])
    print(f'\n核对：Z1a..Z1h（持5日）合计 {int(tot)} / Z0 {z0} = {100*tot/z0:.2f}%（差值来自第9根及以后）')
    df.to_csv('gen_ladder.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    main()
