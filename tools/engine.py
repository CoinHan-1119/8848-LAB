# -*- coding: utf-8 -*-
"""8848 回测引擎 V1.1：列裁剪 + 4 路并行 + 指标缓存

用法：
    python3 tools/engine.py cache            # 建指标缓存（4 路并行，只跑一次）
    python3 tools/engine.py run --kpos 3     # 用缓存撮合，参数改一次只读缓存

口径与 V1.0（build_z0.py）逐笔一致：同一套过滤、同一套费用、同一套顺延规则。
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from brick_lib import DB, brick_series

OUT = os.path.join(HERE, 'out')
CACHE = os.path.join(OUT, 'cache')
os.makedirs(CACHE, exist_ok=True)
CF = 10000.0
HOLD = (1, 3, 5)
COLS_Q = ['date', 'qfq_open', 'qfq_high', 'qfq_low', 'qfq_close']
COLS_R = ['tradable', 'open', 'pre_close', 'limit_pct', 'is_st']


def one_stock(code):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet', columns=COLS_Q)
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet', columns=COLS_R)
    if len(q) != len(r):
        return None
    ok = r['tradable'].values.astype(bool) & q['qfq_close'].notna().values & q['qfq_high'].notna().values
    if ok.sum() < 140:
        return None
    d = q.loc[ok].reset_index(drop=True)
    rr = r.loc[ok].reset_index(drop=True)
    co = d['qfq_open'].values.astype(float)
    cc = d['qfq_close'].values.astype(float)
    ch = d['qfq_high'].values.astype(float)
    cl = d['qfq_low'].values.astype(float)
    n = len(co)
    b = brick_series(ch, cl, cc)
    prev = np.r_[np.nan, b[:-1]]
    aa = np.isfinite(b) & np.isfinite(prev) & (b > prev)
    aa_prev = np.r_[False, aa[:-1]]
    ccf = aa & ~aa_prev
    ix = np.arange(n)
    lastcc = np.maximum.accumulate(np.where(ccf, ix, -1))
    kpos = np.where(aa & (lastcc >= 0), ix - lastcc + 1, 0)
    xg = np.isfinite(b) & np.isfinite(prev) & (b >= 84) & (prev < 84)
    return pd.DataFrame(dict(date=d['date'].values, brick=b, kpos=kpos.astype('int16'),
                             xg=xg, co=co, ro=rr['open'].values.astype(float),
                             rpc=rr['pre_close'].values.astype(float),
                             lp=rr['limit_pct'].values.astype(float),
                             st=rr['is_st'].values.astype(bool)), )


def build_cache(workers=4, limit=None):
    inst = pd.read_parquet(f'{DB}/instruments.parquet', columns=['code', 'board'])
    codes = inst.loc[inst.board != '北交所', 'code'].tolist()
    if limit:
        codes = codes[:limit]
    t0 = time.perf_counter()
    shards = [[] for _ in range(workers)]
    with Pool(workers) as p:
        for k, (code, df) in enumerate(zip(codes, p.imap(one_stock, codes, chunksize=40))):
            if df is None:
                continue
            df['code'] = code
            shards[k % workers].append(df)
    for i, lst in enumerate(shards):
        if not lst:
            continue
        pd.concat(lst, ignore_index=True).to_parquet(f'{CACHE}/shard{i}.parquet', index=False)
    dt = time.perf_counter() - t0
    json.dump(dict(workers=workers, sec=round(dt, 2), codes=len(codes)), open(f'{CACHE}/meta.json', 'w'))
    print(f'cache built in {dt:.1f}s with {workers} workers -> {CACHE}')
    return dt


def take(s, i, default=np.nan):
    return s[i] if 0 <= i < len(s) else default


def run(kpos_set=(3,), slip=0.0005, stat_from='2019-01-01', quiet=False):
    t0 = time.perf_counter()
    files = sorted(f for f in os.listdir(CACHE) if f.startswith('shard'))
    assert files, '先跑 cache'
    D = pd.concat([pd.read_parquet(f'{CACHE}/{f}') for f in files], ignore_index=True)
    t_read = time.perf_counter() - t0
    rows = []
    for code, g in D.groupby('code', sort=False):
        co = g.co.values
        ro = g.ro.values
        rpc = g.rpc.values
        lp = g.lp.values
        st = g.st.values
        kpos = g.kpos.values
        xg = g.xg.values
        dates = g.date.values
        n = len(co)
        rlu = np.round(rpc * (1 + lp), 2)
        rld = np.round(rpc * (1 - lp), 2)
        for i in np.flatnonzero(xg & np.isin(kpos, kpos_set)):
            if st[i] or i < 125 or i + 6 >= n:
                continue
            bd = i + 1
            if not np.isfinite(co[bd]) or ro[bd] >= rlu[bd] - 1e-6:
                continue
            row = dict(code=code, date=dates[i], buy_date=dates[bd], kpos=int(kpos[i]), bp=co[bd])
            bad = False
            for h in HOLD:
                j = bd + h
                while j < n and not (ro[j] > rld[j] + 1e-6):
                    j += 1
                if j >= n:
                    bad = True
                    break
                row[f'sp{h}'] = co[j]
            if bad:
                continue
            rows.append(row)
    V = pd.DataFrame(rows)
    cut = pd.Timestamp('2023-08-28')
    stamp = np.where(pd.to_datetime(V['buy_date']) < cut, 0.001, 0.0005)
    bpx = V['bp'].values * (1 + slip)
    qty = np.floor(CF / bpx / 100) * 100
    ab = qty * bpx
    cb = np.maximum(ab * 0.00025, 5.0) + ab * 0.00001
    for h in HOLD:
        sp = V[f'sp{h}'].values * (1 - slip)
        amt = qty * sp
        cs = np.maximum(amt * 0.00025, 5.0) + amt * 0.00001 + amt * stamp
        V[f'net{h}'] = (amt - cs - ab - cb) / (ab + cb)
        V[f'gross{h}'] = (amt - ab) / ab
    V['qty'] = qty
    V = V[V['qty'] >= 100].reset_index(drop=True)
    # 先按买入日筛统计区间，再算指标：与基准一致（基准额外剔除买入日早于 2019 的样本）
    W = V[V.buy_date >= np.datetime64(stat_from)]
    out = {}
    for h in HOLD:
        r = W[f'net{h}'].values
        out[h] = dict(笔数=len(r), 每笔净=r.mean(), 胜率=(r > 0).mean(),
                      毛均值=W[f'gross{h}'].mean())
    dt = time.perf_counter() - t0
    if not quiet:
        for h in HOLD:
            print(f"{h}天: {out[h]['笔数']:,} 笔 / 每笔 {out[h]['每笔净']*100:+.4f}% / "
                  f"胜率 {out[h]['胜率']*100:.2f}%")
        print(f'总耗时 {dt:.1f}s（读缓存 {t_read:.1f}s）')
    return V, out, dt, t_read


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cache', 'run'])
    ap.add_argument('--kpos', default='3')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.cmd == 'cache':
        build_cache(a.workers)
    else:
        ks = tuple(int(x) for x in a.kpos.split(','))
        V, st, dt, tr = run(ks)
        if a.out:
            V.to_parquet(a.out, index=False)
            print('saved', a.out)
