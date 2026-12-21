# -*- coding: utf-8 -*-
"""重算 D0 / 单条 / 阶梯，输出 结果.csv 与待填数字"""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
V = pd.read_parquet(f'{OUT}/step.parquet')
V['buy_date'] = pd.to_datetime(V['buy_date'])
V = V[V.buy_date >= pd.Timestamp('2019-01-01')].reset_index(drop=True)
V['gross'] = (V.sp * V.qty5 - V.bp * V.qty5) / (V.bp * V.qty5)
CAL = sorted(V.buy_date.unique())
IN = (pd.Timestamp('2019-01-01'), pd.Timestamp('2023-12-31'))
OU = (pd.Timestamp('2024-01-01'), pd.Timestamp('2099-01-01'))


def met(g, per=None):
    if per is not None:
        g = g[(g.buy_date >= per[0]) & (g.buy_date <= per[1])]
    r = g.net5.values
    if len(r) < 30:
        return None
    w, ls = r[r > 0], r[r < 0]
    de = g.groupby('buy_date').net5.mean()
    eq = np.cumprod(1 + de.reindex(CAL).fillna(0.0).values)
    return dict(笔数=len(r), 日数=int(g.buy_date.nunique()), 每笔=r.mean(), 毛=g.gross.mean(),
                成本bp=(g.gross.mean() - r.mean()) * 1e4, 胜率=(r > 0).mean(),
                盈亏比=(w.mean() / abs(ls.mean())) if len(w) and len(ls) else np.nan,
                日等权=de.mean(), 回撤=(eq / np.maximum.accumulate(eq) - 1).min(),
                内=met(g, IN)['每笔'] if per is None else np.nan,
                外=met(g, OU)['每笔'] if per is None else np.nan)


locked = (V.ds2 >= 1) & (V.ds2 <= 42)
SING = [('基准', 'D0 裸信号', pd.Series(True, index=V.index)),
        ('K', 'K1 阳线', V.k1 == 1), ('K', 'K2 上影≤实体/2', V.k2 == 1),
        ('K', 'K3 实体≥2%', V.k3 == 1), ('K', 'K4 前14日无涨停', V.k4 == 1),
        ('K', 'K5 当日涨幅≤5%且不涨停', V.k7 == 1),
        ('M', 'M1 收盘<MA60', V.f1 == 1),
        ('M', 'M2 白线低于黄线且5日收敛', V.k5 == 1),
        ('M', 'M3 白线下满20日', V.k6 == 1),
        ('Z', 'Z9 顶部封锁42日(D2)', ~locked)]
KEY = [('K', 'K1 阳线', V.k1 == 1), ('K', 'K2 +上影≤实体/2', V.k2 == 1),
       ('K', 'K3 +实体≥2%', V.k3 == 1), ('K', 'K4 +前14日无涨停', V.k4 == 1),
       ('M', 'M2 +白线低于黄线且5日收敛', V.k5 == 1), ('M', 'M3 +白线下满20日', V.k6 == 1),
       ('K', 'K5 +涨幅≤5%且不涨停', V.k7 == 1), ('M', 'M1 +收盘<MA60', V.f1 == 1),
       ('Z', 'Z9 +D2封锁42日', ~locked)]

ROWS = []


def add(dim, code, name, kind, s):
    ROWS.append(dict(维度=dim, 编号=code, 档次=name, 类型=kind, 笔数=s['笔数'], 买入日数=s['日数'],
                     保留率=round(s['笔数'] / len(V) * 100, 2), 每笔净=round(s['每笔'] * 100, 4),
                     毛收益=round(s['毛'] * 100, 4), 平均成本bp=round(s['成本bp'], 1),
                     胜率=round(s['胜率'] * 100, 2), 盈亏比=round(s['盈亏比'], 2),
                     日等权=round(s['日等权'] * 100, 4), 最大回撤=round(s['回撤'] * 100, 2),
                     样本内每笔=round(s['内'] * 100, 4), 样本外每笔=round(s['外'] * 100, 4),
                     过26bp='是' if s['每笔'] > 0 else '否'))


for dim, nm, m in SING:
    add(dim, nm.split()[0], nm, '单独加', met(V[m]))
m = pd.Series(True, index=V.index)
for i, (dim, nm, mm) in enumerate(KEY, 1):
    m = m & mm
    add(dim, f'L{i}', f'第{i}级 {nm}', '阶梯累加', met(V[m]))
D = pd.DataFrame(ROWS)
import sys as _sys
_csv = _sys.argv[1] if len(_sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'V1.0-K0V0Z0M0_20261220', '结果.csv')
D.to_csv(_csv, index=False, encoding='utf-8-sig')
pd.set_option('display.width', 220)
print(D.to_string(index=False))
d0 = D.iloc[0]
print('\nD0: 笔数=%d 每笔=%.4f%% 毛=%.4f%% 成本=%.1fbp 胜率=%.2f%% 盈亏比=%.2f 内=%.4f%% 外=%.4f%% 日等权=%.4f%% 回撤=%.2f%%'
      % (d0.笔数, d0.每笔净, d0.毛收益, d0.平均成本bp, d0.胜率, d0.盈亏比, d0.样本内每笔, d0.样本外每笔, d0.日等权, d0.最大回撤))
print('差成本 bp =', round(d0.平均成本bp - d0.毛收益 * 100, 1))
