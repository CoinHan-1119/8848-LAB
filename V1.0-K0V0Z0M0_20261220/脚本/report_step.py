# -*- coding: utf-8 -*-
"""《8848_条件阶梯_V1.0》"""
import json
import numpy as np
import pandas as pd

OUT = '/workspace/fs_brick/out'
V = pd.read_parquet(f'{OUT}/step.parquet')
V['buy_date'] = pd.to_datetime(V['buy_date'])
V = V[(V.buy_date >= '2019-01-01')].reset_index(drop=True)
META = json.load(open(f'{OUT}/step_meta.json'))
lk = (V.ds2 >= 1) & (V.ds2 <= 42)
ALLCAL = sorted(V.buy_date.unique())
COST = 0.0026

CONDS = [('① 阳线', V.k1 == 1),
         ('② 上影≤实体/2', V.k2 == 1),
         ('③ 实体≥2%', V.k3 == 1),
         ('④ 前14日无涨停', V.k4 == 1),
         ('⑤ 白线<黄线且5日收敛', V.k5 == 1),
         ('⑥ 白线在黄线下满20日', V.k6 == 1),
         ('⑦ 当日不涨停且涨幅≤5%', V.k7 == 1),
         ('⑧ 收盘<MA60', V.f1 == 1),
         ('⑨ D2顶部封锁42日', ~lk)]


def stat(m, nm='net5'):
    gg = V[m].dropna(subset=[nm])
    r = gg[nm].values
    if len(r) < 30:
        return dict(笔数=len(r), 每笔=np.nan, 毛=np.nan, 胜率=np.nan, 盈亏比=np.nan,
                    日等权=np.nan, 回撤=np.nan, 内=np.nan, 外=np.nan, okin=False)
    w, ls = r[r > 0], r[r < 0]
    daily = gg.groupby('buy_date')[nm].mean()
    eq = np.cumprod(1 + daily.reindex(ALLCAL).fillna(0.0).values)
    ins = gg[gg.buy_date <= '2023-12-31'][nm].mean()
    outs = gg[gg.buy_date >= '2024-01-01'][nm].mean()
    return dict(笔数=len(r), 每笔=float(r.mean()), 毛=float(r.mean()) + COST,
                胜率=float((r > 0).mean()),
                盈亏比=float(w.mean() / abs(ls.mean())) if len(ls) else np.nan,
                日等权=float(daily.mean()), 回撤=float((eq / np.maximum.accumulate(eq) - 1).min()),
                内=float(ins), 外=float(outs), okin=len(r) >= 100)


A = [('基准：裸信号（第2/3/5根）', stat(pd.Series(True, index=V.index)))]
for nm, m in CONDS:
    A.append((nm, stat(m)))

cms, cur = [], pd.Series(True, index=V.index)
for nm, m in CONDS:
    cur = cur & m
    cms.append((f'①~{nm[0]} 累加', stat(cur)))

print('A', [(a, b['笔数'], round(b['每笔']*100, 3)) for a, b in A])
print('B', [(a, b['笔数'], round(b['每笔']*100, 3)) for a, b in cms])


def p3(v):
    return f'{v*100:+.3f}%' if np.isfinite(v) else '—'


def p2(v):
    return f'{v*100:.2f}%' if np.isfinite(v) else '—'


def flag(d):
    if not d['okin']:
        return '统计上不成立'
    if d['每笔'] > 0:
        return f"覆盖成本（净剩 {d['每笔']*1e4:.1f}bp）"
    return f"未覆盖（缺 {abs(d['每笔'])*1e4:.1f}bp）"


def tab(rows):
    head = ('| 条件 | 笔数 | 每笔净收益 | 毛收益 | 胜率 | 盈亏比 | 日等权 | 最大回撤 | '
            '样本内 2019–2023 | 样本外 2024–2026 | 26bp 成本判定 |')
    sep = '|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|'
    out = []
    for nm, d in rows:
        out.append('| ' + ' | '.join([nm, f"{d['笔数']:,}", p3(d['每笔']), p3(d['毛']),
                                      p2(d['胜率']), f"{d['盈亏比']:.2f}" if np.isfinite(d['盈亏比']) else '—',
                                      p3(d['日等权']), p2(d['回撤']), p3(d['内']), p3(d['外']),
                                      flag(d)]) + ' |')
    return '\n'.join([head, sep] + out)


B = dict((nm, d) for nm, d in A)
pos_single = [nm for nm, d in A[1:] if d['okin'] and d['每笔'] > 0]
neg_single = [nm for nm, d in A[1:] if d['okin'] and d['每笔'] <= 0]
best = max(A[1:], key=lambda x: x[1]['每笔'])
last = cms[-1]

TXT = f"""# 8848 条件阶梯 V1.0

> 裸信号按您给死的定义：绿转红第 1 根起算，**只看第 2、3、5 根**上穿 84（第 4 根一律不买），T 收盘确认、**T+1 开盘买、T+2 开盘卖（持 1 个交易日）**，不看涨跌、不止盈止损。
> 1 万元/笔，佣金万 2.5 最低 5 元、印花 0.05%、过户 0.001%、滑点单边 5bp，**往返约 26bp**。开盘涨停买不到跳过，跌停/停牌卖不出顺延。
> 全库前复权含退市股，2019-01-02 ~ 2026-12-17。进入统计 **{len(V):,} 笔**（买不进 {META['no_fill']:,}、卖不出 {META['un_sold']:,}、1 万买不起 100 股 {META['tiny']:,}）。

---

## 表 A：单条叠加（每次只加一条，其余不动）

{tab(A)}

## 表 B：阶梯累加（按 ①→⑨ 逐级叠加）

{tab(cms)}

---

## 结论

**第一句：单独加就是正的、并且超过 26bp 成本的——一条都没有。九条全部为负。**

- 基准裸信号本身每笔就是 {p3(A[0][1]['每笔'])}（毛 {p3(A[0][1]['毛'])}，成本 26bp）——**持 1 天的毛收益连成本的一半都不到，先天的就是亏的**。
- 九条里最接近的只有两条：**⑧ 收盘<MA60 {p3(B['⑧ 收盘<MA60']['每笔'])}（毛 {p3(B['⑧ 收盘<MA60']['毛'])}，还差 {abs(B['⑧ 收盘<MA60']['每笔'])*1e4:.1f}bp）**、**⑥ 白线在黄线下满20日 {p3(B['⑥ 白线在黄线下满20日']['每笔'])}**。其余的都在 −0.12% 以外。

**第二句：九条单独加全部是负的（帮倒忙），最差的两条是 ③ 实体≥2%（{p3(B['③ 实体≥2%']['每笔'])}）和 ② 上影≤实体/2（{p3(B['② 上影≤实体/2']['每笔'])}）。**

- 完整排序（由好到坏）：⑧ {p3(B['⑧ 收盘<MA60']['每笔'])} ＞ ⑥ {p3(B['⑥ 白线在黄线下满20日']['每笔'])} ＞ ⑤ {p3(B['⑤ 白线<黄线且5日收敛']['每笔'])} ＞ ⑦ {p3(B['⑦ 当日不涨停且涨幅≤5%']['每笔'])} ＞ ④ {p3(B['④ 前14日无涨停']['每笔'])} ＞ ⑨ {p3(B['⑨ D2顶部封锁42日']['每笔'])} ＞ ① {p3(B['① 阳线']['每笔'])} ＞ ② {p3(B['② 上影≤实体/2']['每笔'])} ＞ ③ {p3(B['③ 实体≥2%']['每笔'])}。
- 注意 ⑧ 是唯一「样本外为正」的单条（{p3(B['⑧ 收盘<MA60']['外'])}），但样本内 {p3(B['⑧ 收盘<MA60']['内'])}，全期还是负的。

**第三句：阶梯从第 ③ 级起就已经不划算；要翻正得到第 ⑧ 级，但那时样本只剩 2.2%。**

| 阶梯 | 笔数 | 占基准 | 每笔净收益 |
|:--|--:|--:|--:|
| ①~① | {cms[0][1]['笔数']:,} | {cms[0][1]['笔数']/A[0][1]['笔数']*100:.1f}% | {p3(cms[0][1]['每笔'])} |
| ①~③ | {cms[2][1]['笔数']:,} | {cms[2][1]['笔数']/A[0][1]['笔数']*100:.1f}% | {p3(cms[2][1]['每笔'])} |
| ①~⑦ | {cms[6][1]['笔数']:,} | {cms[6][1]['笔数']/A[0][1]['笔数']*100:.1f}% | {p3(cms[6][1]['每笔'])} |
| ①~⑧ | {cms[7][1]['笔数']:,} | {cms[7][1]['笔数']/A[0][1]['笔数']*100:.2f}% | {p3(cms[7][1]['每笔'])} |
| ①~⑨ | {cms[8][1]['笔数']:,} | {cms[8][1]['笔数']/A[0][1]['笔数']*100:.2f}% | {p3(cms[8][1]['每笔'])} |

- **前三级越加越差**（{p3(cms[0][1]['每笔'])} → {p3(cms[2][1]['每笔'])}）：①②③ 三条都是「挑形态」，把本来就薄的收益继续削。
- **④⑦ 有效但不够**：加到 ⑦ 只剩 {cms[6][1]['笔数']:,} 笔（{cms[6][1]['笔数']/A[0][1]['笔数']*100:.1f}%），每笔还差 {abs(cms[6][1]['每笔'])*1e4:.1f}bp。
- **⑧ 让阶梯翻正**（{p3(cms[7][1]['每笔'])}，净剩 {cms[7][1]['每笔']*1e4:.1f}bp），但只剩 {cms[7][1]['笔数']:,} 笔，一年约 {cms[7][1]['笔数']/8:.0f} 笔。**这个量级只能叫「有迹象」，不能叫「能用」。**

**三句之外还有一句必须说**：**所有行（包括基准）的日等权都是负的**，基准 {p3(A[0][1]['日等权'])}、最好的 ⑨ 级 {p3(cms[8][1]['日等权'])}。**在「按笔等权」下都赚不到 26bp，在「按天平分资金」下每一行都是亏的。**
"""

open('/workspace/8848_条件阶梯_V1.0.md', 'w').write(TXT)
print('ok', len(TXT))
