# -*- coding: utf-8 -*-
"""顶部检测器 D1-D4 + 个股/大盘封锁所需的"距上次触发天数"，逐股一次算完"""
import sys, os, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, brick_series

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)


def build_code(code, sig_dates, is_bse=False):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
    ok = r['tradable'].values & q['qfq_close'].notna().values & q['qfq_high'].notna().values
    d = q.loc[ok].reset_index(drop=True)
    rr = r.loc[ok].reset_index(drop=True)
    if len(d) < 130:
        return None
    c = d['qfq_close'].values.astype(float)
    h = d['qfq_high'].values.astype(float)
    l = d['qfq_low'].values.astype(float)
    o = d['qfq_open'].values.astype(float)
    vol = rr['volume'].values.astype(float)
    dates = d['date'].values.astype('datetime64[ns]')
    n = len(c)
    ar = np.arange(n)
    s = pd.Series

    hh60 = s(h).rolling(60).max().values
    ll60 = s(l).rolling(60).min().values
    hc60 = s(c).rolling(60).max().values
    ma20 = s(c).rolling(20).mean().values
    v5 = s(vol).rolling(5).mean().values
    with np.errstate(invalid='ignore', divide='ignore'):
        pos60 = (c - ll60) / (hh60 - ll60)
    ret = c / s(c).shift(1).values - 1

    # D1 放量滞涨
    d1 = (vol >= 1.8 * v5) & (np.abs(ret) < 0.01) & (pos60 >= 2 / 3)

    # D2 长上影 / 看跌吞没
    rng = h - l
    up_sh = h - np.maximum(o, c)
    long_sh = (rng > 0) & (up_sh >= 0.5 * rng)
    po, pc = np.r_[np.nan, o[:-1]], np.r_[np.nan, c[:-1]]
    engulf = (pc > po) & (o >= pc) & (c <= po) & (c < o)
    d2 = (long_sh | engulf) & (pos60 >= 2 / 3)

    # D3 20日内创60日新高 + 今日跌破MA20
    newhigh = (c >= hc60 - 1e-9) & np.isfinite(hc60)
    nh20 = s(newhigh.astype(float)).rolling(20).max().shift(1).fillna(0).values > 0
    d3 = nh20 & (c < ma20)

    # D4 双头破颈线
    d4 = np.zeros(n, dtype=bool)
    if n > 90:
        hc60s = hc60
        # 粗筛：今日收盘跌破近5日最低收盘
        brk = c < s(c).shift(1).rolling(5).min().values
        cand = np.flatnonzero(brk & (ar >= 80))
        for T in cand:
            lo = T - 59
            seg = c[lo:T + 1]
            p1 = int(np.argmax(seg))
            if p1 >= T - 10:
                continue
            mid = c[lo + p1:T]
            t = int(np.argmin(mid)) + p1
            if t >= T - 2:
                continue
            p2 = float(np.max(c[lo + t:T]))
            c1 = seg[p1]
            if abs(p2 / c1 - 1) >= 0.03:
                continue
            if c[lo + t] > min(c1, p2) * 0.95:
                continue
            if c[T] >= c[lo + t]:
                continue
            d4[T] = True

    def since(trig):
        last = np.maximum.accumulate(np.where(trig, ar, -10 ** 6))
        ds = ar - last
        ds[last < 0] = 9999
        return np.minimum(ds, 9999).astype(np.int16)

    idx = np.searchsorted(dates, sig_dates)
    valid = (idx < n)
    idx = idx[valid]
    valid &= (dates[np.minimum(idx, n - 1)] == sig_dates[valid])
    if valid.sum() == 0:
        return None
    idx = idx[valid]
    out = pd.DataFrame({'code': code, 'date': sig_dates[valid],
                        'ds1': since(d1)[idx], 'ds2': since(d2)[idx],
                        'ds3': since(d3)[idx], 'ds4': since(d4)[idx]})
    stat = pd.DataFrame({'code': code, 'date': dates,
                         'd1': d1, 'd2': d2, 'd3': d3, 'd4': d4})
    return out, stat


def main():
    A = pd.read_parquet(f'{OUT}/signals_a.parquet')
    inst = pd.read_parquet(f'{DB}/instruments.parquet')[['code', 'board']]
    bse = set(inst.loc[inst.board == '北交所', 'code'])
    A = A[~A.code.isin(bse)]
    grp = {k: v.values.astype('datetime64[ns]') for k, v in
           A.groupby('code')['date']}
    outs, stats = [], []
    t0 = time.time()
    for k, code in enumerate(inst['code']):
        sd = grp.get(code)
        if sd is None:
            continue
        r = build_code(code, sd, code in bse)
        if r is None:
            continue
        outs.append(r[0]); stats.append(r[1])
        if (k + 1) % 1000 == 0:
            print(k + 1, f'{time.time()-t0:.0f}s', flush=True)
    S = pd.concat(outs, ignore_index=True)
    S.to_parquet(f'{OUT}/top_sig.parquet', index=False)
    ST = pd.concat(stats, ignore_index=True)
    ST.to_parquet(f'{OUT}/top_daily.parquet', index=False)
    print('top_sig', S.shape, 'top_daily', ST.shape, flush=True)

    # 大盘：全A等权指数 + 涨家数占比
    B = pd.read_parquet(f'{OUT}/breadth.parquet')
    B['date'] = pd.to_datetime(B['date'])
    B = B.sort_values('date').reset_index(drop=True)
    P = pd.read_parquet(f'{OUT}/panel.parquet')
    P['date'] = pd.to_datetime(P['date'])
    P = P[P.date >= '2018-06-01']
    piv = P.pivot_table(index='date', columns='code', values='close', aggfunc='last').sort_index().ffill()
    rets = piv.pct_change()
    mkt = rets.mean(axis=1).fillna(0)
    idx = (1 + mkt).cumprod() * 1000
    ma20 = idx.rolling(20).mean()
    M = pd.DataFrame({'date': idx.index, 'mkt': idx.values, 'ma20': ma20.values})
    B = B.merge(M, on='date', how='left')
    B['trig_breadth'] = B.m017 < 40
    B['trig_index'] = B.mkt < B.ma20
    B['trig_any'] = B.trig_breadth | B.trig_index
    B.to_parquet(f'{OUT}/mkt.parquet', index=False)
    print('mkt', B[['trig_breadth', 'trig_index', 'trig_any']].mean().round(3).to_dict())


if __name__ == '__main__':
    main()
