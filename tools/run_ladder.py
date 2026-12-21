# -*- coding: utf-8 -*-
"""单条过滤的阶梯（判断每条值多少钱）
固定：砖柱绿转红第 2 根、T+1 开盘买、第 1/3/5 个交易日开盘卖、成本 0.288%
A 裸 / B +前60日无涨停 / C +前60日无跳空 / D +前60日无死叉 / E +白线下10日收敛 / F 五条全加
输出 ladder.csv，列固定 group,horizon,n,win_rate,gross_mean,net_mean（概率与均值单位均为 %）
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, HOLDS, COST, BOARD_THR   # noqa: E402

GROUPS = ['A', 'B', 'C', 'D', 'E', 'F']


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
                         'net_mean': round(s.mean() - COST, 4)})
    df = pd.DataFrame(rows, columns=['group', 'horizon', 'n', 'win_rate', 'gross_mean', 'net_mean'])
    print(df.to_string(index=False))
    df.to_csv('ladder.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
