# -*- coding: utf-8 -*-
"""8848 阶梯：第 2/3/5 根上穿 84，T+1 开盘买、T+2 开盘卖（持 1 日）"""
import sys, os, json, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, brick_series

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
CF = 10000.0


def main():
    T = pd.read_parquet(f'{OUT}/top_sig.parquet')[['code', 'date', 'ds2']]
    DS = {(c, d): int(v) for c, d, v in zip(T.code.values, T.date.values, T.ds2.values)}
    inst = pd.read_parquet(f'{DB}/instruments.parquet')[['code', 'board']]
    codes = inst.loc[inst.board != '北交所', 'code'].tolist()
    res, t0 = [], time.time()
    skip = dict(no_fill=0, un_sold=0, base=0)
    for nc, code in enumerate(codes):
        q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
        r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
        if len(q) != len(r):
            continue
        ok = r['tradable'].values.astype(bool) & q['qfq_close'].notna().values & q['qfq_high'].notna().values
        d = q.loc[ok].reset_index(drop=True)
        rr = r.loc[ok].reset_index(drop=True)
        if len(d) < 130:
            continue
        co = d['qfq_open'].values.astype(float)
        cc = d['qfq_close'].values.astype(float)
        ch = d['qfq_high'].values.astype(float)
        cl = d['qfq_low'].values.astype(float)
        ro = rr['open'].values.astype(float)
        rh = rr['high'].values.astype(float)
        rc = rr['close'].values.astype(float)
        rpc = rr['pre_close'].values.astype(float)
        lp = rr['limit_pct'].values.astype(float)
        rlu = np.round(rpc * (1 + lp), 2)
        rld = np.round(rpc * (1 - lp), 2)
        is_st = rr['is_st'].values.astype(bool)
        dates = d['date'].values.astype('datetime64[ns]')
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
        s = pd.Series(cc)
        ma60 = s.rolling(60).mean().values
        H = ((s.rolling(14).mean() + s.rolling(28).mean() + s.rolling(57).mean()
              + s.rolling(114).mean()) / 4).values
        Bv = s.ewm(span=10, adjust=False).mean().ewm(span=10, adjust=False).mean().values
        diff = H - Bv
        up_lim = np.zeros(n, dtype=bool)
        for j in range(1, n):
            if np.isfinite(rlu[j]) and rc[j] >= rlu[j] - 0.005:
                up_lim[j] = True
        for i in np.flatnonzero(xg & ((kpos == 2) | (kpos == 3) | (kpos == 5))):
            if is_st[i] or i < 125 or i + 2 >= n:
                continue
            skip['base'] += 1
            bd = i + 1
            if not np.isfinite(co[bd]) or ro[bd] >= rlu[bd] - 1e-6:
                skip['no_fill'] += 1
                continue
            j = i + 2
            while j < n and not (ro[j] > rld[j] + 1e-6):
                j += 1
            if j >= n:
                skip['un_sold'] += 1
                continue
            body = abs(rc[i] - ro[i])
            upper = rh[i] - max(ro[i], rc[i])
            chg = rc[i] / rpc[i] - 1 if rpc[i] > 0 else np.nan
            row = dict(code=code, date=dates[i], buy_date=dates[bd], kpos=int(kpos[i]), bp=co[bd],
                       sp=co[j], sd=dates[j],
                       k1=float(rc[i] > ro[i]),
                       k2=float(body > 0 and upper <= body / 2.0),
                       k3=float(ro[i] > 0 and body / ro[i] >= 0.02),
                       k4=float(not up_lim[i - 14:i].any()),
                       k5=float(np.isfinite(diff[i]) and diff[i] > 0 and np.isfinite(diff[i - 5])
                                and diff[i] < diff[i - 1] < diff[i - 2] < diff[i - 3]
                                < diff[i - 4] < diff[i - 5]),
                       k6=float(np.isfinite(diff[i - 20]) and (diff[i - 20:i + 1] > 0).all()),
                       k7=float(np.isfinite(chg) and chg <= 0.05 and not up_lim[i]),
                       f1=float(cc[i] < ma60[i]) if np.isfinite(ma60[i]) else 0.0,
                       ds2=DS.get((code, dates[i]), 9999))
            res.append(row)
        if (nc + 1) % 900 == 0:
            print(nc + 1, len(res), f'{time.time()-t0:.0f}s', flush=True)
    V = pd.DataFrame(res)
    # 印花税：2023-08-28 前 0.1%，之后 0.05%（按买入日切换）
    cut = pd.Timestamp('2023-08-28')
    stamp = np.where(pd.to_datetime(V['buy_date']) < cut, 0.001, 0.0005)
    for slip, tag in ((0.0005, '5'), (0.001, '10')):
        bpx = V['bp'].values * (1 + slip)
        qty = np.floor(CF / bpx / 100) * 100
        sp = V['sp'].values * (1 - slip)
        ab = qty * bpx
        amt_s = qty * sp
        cb = np.maximum(ab * 0.00025, 5.0) + ab * 0.00001
        cs = np.maximum(amt_s * 0.00025, 5.0) + amt_s * 0.00001 + amt_s * stamp
        V[f'net{tag}'] = (amt_s - cs - ab - cb) / (ab + cb)
        V[f'qty{tag}'] = qty
    n_all = len(V)
    V = V[V['qty5'] >= 100].reset_index(drop=True)
    skip['tiny'] = n_all - len(V)
    V.to_parquet(f'{OUT}/step.parquet', index=False)
    json.dump(skip, open(f'{OUT}/step_meta.json', 'w'))
    print('rows', V.shape, V.kpos.value_counts().to_dict(), skip, f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
