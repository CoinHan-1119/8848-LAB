# -*- coding: utf-8 -*-
"""把 b2m10g60_raw.csv 汇总成结果表并打印"""
import numpy as np
import pandas as pd

COST = 0.288
r = pd.read_csv('b2m10g60_raw.csv')
ok = r[r['drop'].isna() | (r['drop'] == '')].copy()
for k in (1, 3, 5):
    ok[f'g{k}'] = ok[f'g{k}'].astype(float) * 100

rows = []


def add(tag, d):
    for k in (1, 3, 5):
        s = d[f'g{k}'].dropna()
        rows.append({'组': tag, '持有交易日': k, '笔数': len(s), '上涨概率%': round(100 * (s > 0).mean(), 2),
                     '毛均值%': round(s.mean(), 4), '毛中位%': round(s.median(), 4),
                     '净均值%': round(s.mean() - COST, 4), '净中位%': round(s.median() - COST, 4)})


add('全部', ok)
add('T同时上穿84', ok[ok['up84']])
add('剔除ST', ok[~ok['st']])
res = pd.DataFrame(rows)
print(res.to_string(index=False))

yr = ok.groupby('year').size()
yt = pd.DataFrame({'年份': yr.index, '笔数': yr.values, '占比%': (yr.values / len(ok) * 100).round(2),
                   '持1毛均值%': ok.groupby('year')['g1'].mean().round(4).values,
                   '持3毛均值%': ok.groupby('year')['g3'].mean().round(4).values,
                   '持5毛均值%': ok.groupby('year')['g5'].mean().round(4).values,
                   '持5上涨概率%': (ok.groupby('year')['g5'].apply(lambda s: 100 * (s.dropna() > 0).mean())).round(2).values})
print(yt.to_string(index=False))

d = ok.groupby('date').size()
print('信号日数', d.size, '最大单日', pd.Timestamp(d.idxmax()).date(), int(d.max()),
      '占比 %.2f%%' % (100 * d.max() / len(ok)))
print('未成交剔除', r['drop'].value_counts().to_dict())
res.to_csv('b2m10g60_结果.csv', index=False, encoding='utf-8-sig')
yt.to_csv('b2m10g60_按年.csv', index=False, encoding='utf-8-sig')
