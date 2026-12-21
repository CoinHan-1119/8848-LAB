# -*- coding: utf-8 -*-
"""Z0 / Z1A(第2根) / Z1B(第3根) 三组对照（K0/V0/M0，不叠加任何其他过滤）
Z0  = 红柱上穿 84 当天，不限第几根
Z1A = 上穿 84 且恰好是绿转红后的第 2 根红柱
Z1B = 上穿 84 且恰好是绿转红后的第 3 根红柱
成交：T+1 开盘买，第 1/3/5 个交易日开盘卖；成本 0.288%
输出 z0z1b.csv，列 group,horizon,n,win_rate,gross_mean,net_mean,median
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, HOLDS, COST, BOARD_THR   # noqa: E402

MAP = {'L0': 'Z0', 'L1': 'Z1A', 'L2': 'Z1B'}


def main():
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    buf = {k: {h: [] for h in HOLDS} for k in MAP}
    with Pool(5) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is None:
                continue
            for key in MAP:
                mask, out = res[key]
                for h in HOLDS:
                    sel = mask & out[f'v{h}']
                    buf[key][h].append(out[h][sel].astype(np.float32))

    rows = []
    for key in MAP:
        for h in HOLDS:
            s = np.concatenate(buf[key][h]).astype(float)
            rows.append({'group': MAP[key], 'horizon': h, 'n': len(s),
                         'win_rate': round(100 * (s > 0).mean(), 2),
                         'gross_mean': round(s.mean(), 4),
                         'net_mean': round(s.mean() - COST, 4),
                         'median': round(float(np.median(s)), 4)})
    df = pd.DataFrame(rows, columns=['group', 'horizon', 'n', 'win_rate',
                                     'gross_mean', 'net_mean', 'median'])
    print(df.to_string(index=False))
    df.to_csv('z0z1b.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    main()
