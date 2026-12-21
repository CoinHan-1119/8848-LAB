# -*- coding: utf-8 -*-
"""基准 / 消融对照：同数据、同成交口径（T+1 开盘买、T+2/T+4/T+6 开盘卖）、同成本 28.8bp
- base : 全市场每个股票日都算一次（不做任何筛选）
- g2   : 只留砖柱绿转红后的第 2 根红柱
- g2m  : 只留 第2根红柱 + 白线在黄线下满10日且差值收窄
- full : 主口径（再加 60 日无涨停/无跳空/无死叉），用于与上一轮 5,942 笔对账
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, brick_series, load_calendar      # noqa: E402

SIG_START = np.datetime64('2019-01-01')
SIG_END = np.datetime64('2026-12-17')
WARM = 250
COST = 0.288
HOLDS = (1, 3, 5)
BOARD_THR = {'沪市主板': 0.098, '深市主板': 0.098, '创业板': 0.198, '科创板': 0.198}


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def one_stock(code, board, cal):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
    if len(q) != len(r):
        return None
    ok = (r['tradable'].values.astype(bool) & q['qfq_close'].notna().values
          & q['qfq_high'].notna().values & q['qfq_low'].notna().values
          & q['qfq_open'].notna().values)
    q = q.loc[ok].reset_index(drop=True)
    r = r.loc[ok].reset_index(drop=True)
    n = len(q)
    if n < 130:
        return None
    c = q['qfq_close'].values.astype(float)
    hi = q['qfq_high'].values.astype(float)
    l = q['qfq_low'].values.astype(float)
    o = q['qfq_open'].values.astype(float)
    dates = q['date'].values.astype('datetime64[ns]')
    lp = r['limit_pct'].values.astype(float)
    pc = r['pre_close'].values.astype(float)
    r_open = r['open'].values.astype(float)

    ci = np.searchsorted(cal, dates)
    # 买入日 = 日历下一个交易日
    j = np.minimum(np.searchsorted(ci, ci + 1), n - 1)
    vbuy = (ci[j] == ci + 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        up_px = np.round(pc * (1 + lp) + 1e-9, 2)
        dn_px = np.round(pc * (1 - lp) - 1e-9, 2)
    vbuy &= ~((lp > 0) & np.isfinite(lp) & (r_open >= up_px - 0.005))
    vbuy &= np.isfinite(o[j]) & (o[j] > 0)

    inwin = (dates >= SIG_START) & (dates <= SIG_END)

    out = {}
    for hd in HOLDS:
        k = np.minimum(np.searchsorted(ci, ci + 1 + hd), n - 1)
        vsell = (ci[k] == ci + 1 + hd)
        vsell &= ~((lp > 0) & np.isfinite(lp) & (r_open <= dn_px + 0.005))
        vsell &= np.isfinite(o[k]) & (o[k] > 0)
        v = vbuy & vsell
        with np.errstate(invalid='ignore', divide='ignore'):
            out[hd] = (o[k] / o[j] - 1.0) * 100
        out[f'v{hd}'] = v
        if hd == 3:
            out['sell_idx3'] = k
    v5 = out['v5']
    out['v'] = v5                                   # 1/3/5 都成立的行用于基准
    out['buy_idx'] = j
    out['cap'] = r['close'].values * r['float_shares'].values   # 流通市值（元），T 日
    out['pctA'] = c / np.r_[np.nan, c[:-1]] - 1                 # 当日涨幅 = 收盘/昨收−1
    with np.errstate(invalid='ignore', divide='ignore'):
        out['bodyB'] = np.abs(c - o) / o                        # 实体高度 = |收−开|/开

    # 砖柱第2根
    brick = brick_series(hi, l, c)
    prevb = np.r_[np.nan, brick[:-1]]
    aa = brick > prevb
    cc = aa & ~np.r_[False, aa[:-1]]
    last_cc = np.maximum.accumulate(np.where(cc, np.arange(n), -1))
    gen = np.where(last_cc >= 0, np.arange(n) - last_cc + 1, 0)

    white = ema(ema(c, 10), 10)
    ma = lambda k2: pd.Series(c).rolling(k2).mean().values
    yellow = (ma(14) + ma(28) + ma(57) + ma(114)) / 4
    diff = yellow - white
    below = white < yellow
    dc = below & ~np.r_[True, below[:-1]]
    dc[0] = False
    below10 = pd.Series(below.astype(float)).rolling(10).min().values > 0
    conv = diff < pd.Series(diff).shift(10).values
    s_lu = pd.Series((np.where(np.isfinite(np.r_[np.nan, c[:-1]]),
                               c / np.r_[np.nan, c[:-1]] - 1, -9) >= BOARD_THR[board]).astype(float)
                     ).rolling(60).max().shift(1).values > 0
    s_gap = pd.Series((o > np.r_[np.nan, hi[:-1]]).astype(float)).rolling(60).max().shift(1).values > 0
    s_dc = pd.Series(dc.astype(float)).rolling(60).max().shift(1).values > 0
    # 前 10 个交易日（T-10~T-1）有无涨停：库内 limit_up 口径 与 板块阈值口径
    lu_db = r['limit_up'].values.astype(bool)
    lu_thr = np.where(np.isfinite(np.r_[np.nan, c[:-1]]),
                      c / np.r_[np.nan, c[:-1]] - 1 >= BOARD_THR[board], False)
    s_ludb10 = pd.Series(lu_db.astype(float)).rolling(10).max().shift(1).values > 0
    s_luthr10 = pd.Series(lu_thr.astype(float)).rolling(10).max().shift(1).values > 0

    m_g2 = (gen == 2) & np.isfinite(brick)
    m_g2m = m_g2 & below10 & conv
    m_full = m_g2m & ~s_lu & ~s_gap & ~s_dc
    warm = np.arange(n) >= WARM
    base = inwin & warm
    # 上穿 84（规格卡口径：昨 <84、今 ≥84）
    m84 = (prevb < 84) & (brick >= 84)
    out['gen'] = gen
    out['brick'] = brick
    for w_ in (10, 20, 40, 60):
        out[f'lu{w_}'] = pd.Series(lu_db.astype(float)).rolling(w_).max().shift(1).values > 0
    res = {
        'dates': dates,
        'base': (inwin, out),
        'g2': (base & m_g2, out),
        'g2m': (base & m_g2m, out),
        'full': (base & m_full, out),
        # 阶梯：A 裸信号 / B 加无涨停 / C 加无跳空 / D 加无死叉 / E 加白线收敛 / F 全加
        'A': (base & m_g2, out),
        'B': (base & m_g2 & ~s_lu, out),
        'C': (base & m_g2 & ~s_gap, out),
        'D': (base & m_g2 & ~s_dc, out),
        'E': (base & m_g2m, out),
        'F': (base & m_full, out),
        # Z0/Z1：上穿 84 不限根数 / 上穿 84 且第 2 根红柱；OLD：第 2 根红柱不带 84
        # L2 = 上穿 84 且第 3 根红柱
        'L0': (base & m84, out),
        'L1': (base & m84 & m_g2, out),
        'L2': (base & m84 & (gen == 3) & np.isfinite(brick), out),
        'OLD': (base & m_g2, out),
        # 砖形图第几根：Z0 = 任意根，Z1a..Z1h = 上穿 84 那一根正好是第 1..8 根
        'Z0': (base & m84, out),
        # K 维：Z1c 上加「前 10 日无涨停」，库内 limit_up 口径 / 板块阈值口径
        'Z1cK1a': (base & m84 & (gen == 3) & np.isfinite(brick) & ~s_ludb10, out),
        'Z1cK1a_thr': (base & m84 & (gen == 3) & np.isfinite(brick) & ~s_luthr10, out),
    }
    # 窗口阶梯：前 N 个交易日无涨停（库内 limit_up），N = 10/20/40/60
    for win_, lab_ in ((10, 'Z1cK1b'), (20, 'Z1cK1c'), (40, 'Z1cK1d'), (60, 'Z1cK1f')):
        ok_w = pd.Series(lu_db.astype(float)).rolling(win_).max().shift(1).values == 0
        res[lab_] = (base & m84 & (gen == 3) & np.isfinite(brick) & ok_w, out)
    for k in range(1, 9):
        res['Z1' + chr(96 + k)] = (base & m84 & (gen == k) & np.isfinite(brick), out)
    return res


def main():
    cal = load_calendar()
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    buf = {k: {h: [] for h in HOLDS} for k in ('base', 'g2', 'g2m', 'full')}
    with Pool(5) as p:
        for res in p.starmap(one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)],
                             chunksize=20):
            if res is None:
                continue
            for key, (mask, out) in res.items():
                if key not in buf:
                    continue
                for h in HOLDS:
                    sel = mask & out[f'v{h}']
                    buf[key][h].append(out[h][sel].astype(np.float32))

    rows = []
    for key in ('base', 'g2', 'g2m', 'full'):
        for h in HOLDS:
            s = np.concatenate(buf[key][h]).astype(float)
            rows.append({'组': key, '持有交易日': h, '笔数': len(s),
                         '上涨概率%': round(100 * (s > 0).mean(), 2),
                         '毛均值%': round(s.mean(), 4), '毛中位%': round(np.median(s), 4),
                         '净均值%': round(s.mean() - COST, 4),
                         '净中位%': round(np.median(s) - COST, 4)})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv('b2m10g60_基准对照.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
