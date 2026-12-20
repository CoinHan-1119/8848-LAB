# -*- coding: utf-8 -*-
"""第2根红柱 + 白线在黄线下满10日且差值收敛 + 前60日无涨停/无跳空高开/无死叉
只统计 T+1 开盘买入后第 1/3/5 个交易日的涨跌概率与幅度（毛/净两套）。
用法: python3 run_b2m10g60.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, brick_series, load_calendar      # noqa: E402

SIG_START = np.datetime64('2019-01-01')
SIG_END = np.datetime64('2026-12-17')
WARM = 250           # 上市满 250 根 + 够算 MA114 与 60/10 日窗口
COST = 0.00288       # 28.8bp 往返
HOLDS = (1, 3, 5)
BOARD_THR = {'沪市主板': 0.098, '深市主板': 0.098, '创业板': 0.198, '科创板': 0.198}


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def stock_signals(code, board, cal, cal_pos):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
    if len(q) != len(r):
        return code, None
    # 与 brick_lib.build_stock 同口径：先剔停牌/无价行，否则零波幅日会把砖柱递归打成永久 NaN
    ok = (r['tradable'].values.astype(bool) & q['qfq_close'].notna().values
          & q['qfq_high'].notna().values & q['qfq_low'].notna().values
          & q['qfq_open'].notna().values)
    q = q.loc[ok].reset_index(drop=True)
    r = r.loc[ok].reset_index(drop=True)
    n = len(q)
    if n < WARM + 10:
        return code, None
    c = q['qfq_close'].values.astype(float)
    h = q['qfq_high'].values.astype(float)
    l = q['qfq_low'].values.astype(float)
    o = q['qfq_open'].values.astype(float)
    dates = q['date'].values.astype('datetime64[ns]')
    tradable = np.ones(n, dtype=bool)
    is_st = r['is_st'].values.astype(bool)
    lp = r['limit_pct'].values.astype(float)
    pc_raw = r['pre_close'].values.astype(float)
    r_open = r['open'].values.astype(float)

    # ---- 1. 前 60 日的涨停 / 跳空高开 ----
    pct = c / np.r_[np.nan, c[:-1]] - 1
    lu = np.where(np.isfinite(pct), pct >= BOARD_THR[board], False)
    lu_db = r['limit_up'].values.astype(bool)          # 库内按 limit_rule 判定（含 ST 5%、创业板旧 10%）
    gap = np.where(np.isfinite(np.r_[np.nan, h[:-1]]), o > np.r_[np.nan, h[:-1]], False)

    # ---- 2. 白线 / 黄线 ----
    white = ema(ema(c, 10), 10)
    ma = lambda k: pd.Series(c).rolling(k).mean().values
    yellow = (ma(14) + ma(28) + ma(57) + ma(114)) / 4
    diff = yellow - white
    below = white < yellow

    # ---- 新增：死叉（前一日白≥黄、当日白<黄） ----
    dc = below & ~np.r_[True, below[:-1]]
    dc[0] = False

    # ---- 3. 砖柱：绿转红之后的第 2 根红柱 ----
    brick = brick_series(h, l, c)
    prevb = np.r_[np.nan, brick[:-1]]
    aa = brick > prevb
    cc = aa & ~np.r_[False, aa[:-1]]
    last_cc = np.maximum.accumulate(np.where(cc, np.arange(n), -1))
    gen = np.where(last_cc >= 0, np.arange(n) - last_cc + 1, 0)
    up84 = (brick > 84) & (prevb <= 84)

    s_lu = pd.Series(lu.astype(float)).rolling(60).max().shift(1).values > 0
    s_lu_db = pd.Series(lu_db.astype(float)).rolling(60).max().shift(1).values > 0
    s_gap = pd.Series(gap.astype(float)).rolling(60).max().shift(1).values > 0
    s_dc = pd.Series(dc.astype(float)).rolling(60).max().shift(1).values > 0
    below10 = pd.Series(below.astype(float)).rolling(10).min().values > 0
    conv = diff < pd.Series(diff).shift(10).values

    keep = (gen == 2) & below10 & conv & ~s_lu & ~s_gap & ~s_dc
    keep &= np.isfinite(brick) & np.isfinite(white) & np.isfinite(yellow)
    keep[:WARM] = False
    keep &= (dates >= SIG_START) & (dates <= SIG_END)
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return code, None

    ci = np.searchsorted(cal, dates)
    rows = []
    for i in idx:
        base = ci[i]
        j = np.searchsorted(ci, base + 1)
        rec = {'code': code, 'date': dates[i], 'year': int(str(dates[i])[:4]),
               'drop': '', 'up84': bool(up84[i]),
               'lu_db60': bool(s_lu_db[i]), 'st': bool(is_st[i]),
               'brick': float(brick[i])}
        if j >= n or ci[j] != base + 1 or not tradable[j] or not np.isfinite(o[j]) or o[j] <= 0:
            rec['drop'] = 'buy_unfillable'
            rows.append(rec)
            continue
        if np.isfinite(lp[j]) and lp[j] > 0 and np.isfinite(pc_raw[j]):
            up_px = np.round(pc_raw[j] * (1 + lp[j]) + 1e-9, 2)
            if r_open[j] >= up_px - 0.005:            # 开盘即涨停，买不到
                rec['drop'] = 'buy_limitup_open'
                rows.append(rec)
                continue
        rec['buy_px'] = o[j]
        for k in HOLDS:
            kk = np.searchsorted(ci, base + 1 + k)
            okk = (kk < n and ci[kk] == base + 1 + k and tradable[kk]
                   and np.isfinite(o[kk]) and o[kk] > 0)
            if okk and np.isfinite(lp[kk]) and lp[kk] > 0 and np.isfinite(pc_raw[kk]):
                dn_px = np.round(pc_raw[kk] * (1 - lp[kk]) - 1e-9, 2)
                if r_open[kk] <= dn_px + 0.005:        # 开盘即跌停，卖不出
                    okk = False
            if okk:
                rec[f'g{k}'] = o[kk] / o[j] - 1
                rec[f'sd{k}'] = dates[kk]
            else:
                rec[f'g{k}'] = np.nan
                rec[f'sd{k}'] = np.datetime64('NaT')
        rows.append(rec)
    return code, pd.DataFrame(rows)


def main():
    cal = load_calendar()
    cal_pos = {d: i for i, d in enumerate(cal)}
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    codes = ins['code'].tolist()
    bmap = dict(zip(ins['code'], ins['board']))

    from multiprocessing import Pool
    out = []
    with Pool(5) as p:
        for code, df in p.starmap(stock_signals,
                                  [(c, bmap[c], cal, cal_pos) for c in codes], chunksize=20):
            if df is not None:
                out.append(df)
    res = pd.concat(out, ignore_index=True)
    res.to_csv('b2m10g60_raw.csv', index=False, encoding='utf-8-sig')
    print('未成交剔除：', res['drop'].value_counts().to_dict())
    ok = res[res['drop'] == ''].copy()
    print('信号笔数', len(ok), '股票数', ok['code'].nunique())
    print('T 区间', pd.Timestamp(ok['date'].min()).date(), '~', pd.Timestamp(ok['date'].max()).date())
    print('其中同时上穿84：', int(ok['up84'].sum()))
    print('T 日为 ST：', int(ok['st'].sum()))

    def stat(d, tag):
        print('==', tag, 'N=', len(d))
        for k in HOLDS:
            s = d[f'g{k}'].astype(float).dropna() * 100
            print(f'  持{k}日 N={len(s)} 胜率={100*(s>0).mean():.2f}% '
                  f'毛均值={s.mean():+.4f}% 毛中位={s.median():+.4f}% '
                  f'净均值={s.mean()-COST*100:+.4f}% 净中位={s.median()-COST*100:+.4f}%')
    stat(ok, '全部')
    stat(ok[ok['up84']], '同时上穿84')
    stat(ok[~ok['lu_db60']], '改用库内涨停口径')
    stat(ok[~ok['st']], '剔除ST')

    yr = ok.groupby('year').size()
    print('按年：', {int(k): int(v) for k, v in yr.items()})
    d = ok.groupby('date').size()
    print('最大单日占比', f'{100*d.max()/len(ok):.2f}%', '当日', pd.Timestamp(d.idxmax()).date(), '笔', int(d.max()))
    print('独立信号日数', d.size)


if __name__ == '__main__':
    main()
