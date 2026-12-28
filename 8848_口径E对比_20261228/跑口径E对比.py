# -*- coding: utf-8 -*-
"""口径 E 精确买点对比：只读数据与 brick_lib，不写仓库任何正式文件。"""
import os
import sys
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = '/workspace/8848-LAB-si1kdfhy'
sys.path.insert(0, os.path.join(REPO, 'tools'))
from brick_lib import brick_series  # noqa: E402

DB = '/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.4/A股回测数据库_V1.3_20261225'
OUT = os.path.join(REPO, '8848_口径E对比_20261228')

STAMP_START = pd.Timestamp('2019-01-01')
WARMUP = 250
COST = 0.00288
KPOS = 3
CROSS = 84.0
HOLD = 3
SELL_POSTPONE = 10
LIMIT_TOL = 0.005
WINDOW_END = pd.Timestamp('2027-01-03')


def apply_filters(cand, arrays):
    ro, rc, rh, rpc, lu = arrays
    if cand.size == 0:
        return cand
    cs = np.r_[0, np.cumsum(lu.astype(np.int32))]
    lu60 = np.array([cs[i] - cs[i - 60] for i in cand], dtype=np.int32)
    o = ro[cand]
    c = rc[cand]
    h = rh[cand]
    pc = rpc[cand]
    body_pct = (c - o) / o * 100.0
    upper = (h - c) / o
    body = (c - o) / o
    gap = o / pc - 1.0
    gain = c / pc - 1.0
    keep = ((lu60 == 0)
            & (c > o)
            & (body_pct > 0) & (body_pct <= 8.0)
            & (upper <= 0.25 * body)
            & (gap >= -0.01) & (gap <= 0.01)
            & (gain >= 0.03) & (gain <= 0.08))
    return cand[keep]


def simulate(sig, dates, co, ro, rc, rh, lp, rpc, code, tag_map):
    rows = []
    n = len(co)
    for i in sig:
        bd = i + 1
        cat = tag_map.get(int(i), '')
        if bd >= n:
            rows.append(dict(code=code, date=dates[i], status='pending',
                             reason='no_next_bar', cat=cat))
            continue
        up_px = np.round(rpc[bd] * (1 + lp[bd]), 2) if np.isfinite(lp[bd]) else np.nan
        if not np.isfinite(ro[bd]) or ro[bd] <= 0:
            rows.append(dict(code=code, date=dates[i], status='skip',
                             reason='buy_suspended', cat=cat))
            continue
        if np.isfinite(up_px) and ro[bd] >= up_px - LIMIT_TOL:
            rows.append(dict(code=code, date=dates[i], status='skip',
                             reason='buy_limitup', cat=cat))
            continue
        j = bd + HOLD
        jj = -1
        for extra in range(0, SELL_POSTPONE + 1):
            k = j + extra
            if k >= n:
                break
            if not np.isfinite(ro[k]) or ro[k] <= 0:
                continue
            dn_px = np.round(rpc[k] * (1 - lp[k]), 2) if np.isfinite(lp[k]) else np.nan
            if np.isfinite(dn_px) and ro[k] <= dn_px + LIMIT_TOL:
                continue
            jj = k
            break
        if jj < 0:
            rows.append(dict(code=code, date=dates[i], buy_date=dates[bd],
                             buy_px=co[bd], buy_px_raw=ro[bd], status='pending',
                             reason='sell_not_done', cat=cat))
            continue
        bp = co[bd]
        sp = co[jj]
        gross = sp / bp - 1.0
        rows.append(dict(code=code, date=dates[i], buy_date=dates[bd],
                         sell_date=dates[jj], buy_px=bp, sell_px=sp,
                         buy_px_raw=ro[bd], sell_px_raw=ro[jj],
                         gross=gross, net=gross - COST,
                         status='settled', reason='ok', cat=cat))
    return rows


def one_stock(code):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
    if len(q) != len(r):
        return None
    ok = (r['tradable'].values.astype(bool)
          & q['qfq_close'].notna().values
          & q['qfq_high'].notna().values)
    d = q.loc[ok].reset_index(drop=True)
    rr = r.loc[ok].reset_index(drop=True)
    if len(d) < WARMUP + 5:
        return None
    co = d['qfq_open'].values.astype(float)
    cc = d['qfq_close'].values.astype(float)
    ch = d['qfq_high'].values.astype(float)
    cl = d['qfq_low'].values.astype(float)
    ro = rr['open'].values.astype(float)
    rh = rr['high'].values.astype(float)
    rc = rr['close'].values.astype(float)
    rpc = rr['pre_close'].values.astype(float)
    lp = rr['limit_pct'].values.astype(float)
    lu = rr['limit_up'].values.astype(bool)
    dates = d['date'].values.astype('datetime64[ns]')
    n = len(co)
    ix = np.arange(n)

    b = brick_series(ch, cl, cc)
    if np.all(np.isnan(b)):
        return None
    prev = np.r_[np.nan, b[:-1]]
    aa = np.isfinite(b) & np.isfinite(prev) & (b > prev)
    ccf = aa & ~np.r_[False, aa[:-1]]
    lastcc = np.maximum.accumulate(np.where(ccf, ix, -1))
    kpos = np.where(aa & (lastcc >= 0), ix - lastcc + 1, 0)

    old_cross = (np.isfinite(b) & np.isfinite(prev)
                 & (b >= CROSS) & (prev < CROSS))
    new_e = (aa & np.isfinite(prev)
             & (prev <= CROSS) & (b >= CROSS) & (prev != 0))

    in_win = dates >= np.datetime64(STAMP_START)
    base_ok = (ix >= max(WARMUP, 60)) & in_win
    k3 = base_ok & (kpos == KPOS)
    O = k3 & old_cross
    N = k3 & new_e

    stats = dict(
        old_sig=int(O.sum()), new_sig=int(N.sum()),
        add_84=int((N & ~O & (prev == 84)).sum()),
        add_other=int((N & ~O & (prev != 84)).sum()),
        rem_0=int((O & ~N & (prev == 0)).sum()),
        rem_other=int((O & ~N & (prev != 0)).sum()),
        red_cut=int((k3 & (prev == 84) & (b == 84)).sum()),
        # 不限第3根的原始砖柱层
        old_raw=int((base_ok & old_cross).sum()),
        new_raw=int((base_ok & new_e).sum()),
        raw_add_84_v=int((base_ok & new_e & ~old_cross & (prev == 84)).sum()),
        raw_add_other_v=int((base_ok & new_e & ~old_cross & (prev != 84)).sum()),
        raw_rem_0_v=int((base_ok & old_cross & ~new_e & (prev == 0)).sum()),
        raw_rem_other_v=int((base_ok & old_cross & ~new_e & (prev != 0)).sum()),
        raw_red_cut=int((base_ok & (prev == 84) & (b == 84)).sum()),
    )

    arrays = (ro, rc, rh, rpc, lu)
    old_sig = apply_filters(np.flatnonzero(O), arrays)
    new_sig = apply_filters(np.flatnonzero(N), arrays)

    old_map, new_map = {}, {}
    for i in np.flatnonzero(O):
        cat = 'common' if N[i] else ('old_only_0' if prev[i] == 0 else 'old_only_other')
        old_map[int(i)] = cat
    for i in np.flatnonzero(N):
        cat = 'common' if O[i] else ('new_only_84' if prev[i] == 84 else 'new_only_other')
        new_map[int(i)] = cat

    # 只统计 K 过滤后的信号类别数
    stats['old_keep'] = int(old_sig.size)
    stats['new_keep'] = int(new_sig.size)
    stats['new_keep_add84'] = sum(1 for i in new_sig if new_map.get(int(i)) == 'new_only_84')
    stats['new_keep_addother'] = sum(1 for i in new_sig if new_map.get(int(i)) == 'new_only_other')
    stats['old_keep_rem0'] = sum(1 for i in old_sig if old_map.get(int(i)) == 'old_only_0')

    rows_old = simulate(old_sig, dates, co, ro, rc, rh, lp, rpc, code, old_map)
    rows_new = simulate(new_sig, dates, co, ro, rc, rh, lp, rpc, code, new_map)
    return stats, rows_old, rows_new


def max_consec_losses(net):
    best = cur = 0
    for x in net:
        if x < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize(V):
    S = V[V['status'] == 'settled'].copy()
    S = S[S['date'] <= np.datetime64(WINDOW_END)]
    S = S.sort_values(['sell_date', 'code']).reset_index(drop=True)
    net = S['net'].values.astype(float)
    pend = V[(V['status'] == 'pending') & (V['date'] <= np.datetime64(WINDOW_END))]
    out = dict(
        笔数=int(len(S)),
        胜=int((net > 0).sum()),
        负=int((net < 0).sum()),
        零=int((net == 0).sum()),
        胜率=float((net > 0).mean()),
        每笔净=float(net.mean()),
        每笔毛=float(S['gross'].mean()),
        中位=float(np.median(net)),
        最大连亏=max_consec_losses(net),
        待结算=int(len(pend)),
        总净和_pp=float(net.sum() * 100),
    )
    # 诊断：单日利润占比 / 剔除后
    S['d'] = pd.to_datetime(S['date']).dt.strftime('%Y-%m-%d')
    day_sum = S.groupby('d')['net'].sum()
    top_day = day_sum.idxmax() if len(day_sum) else None
    out['最好日'] = top_day
    out['最好日利润占比'] = float(day_sum.max() / S['net'].sum()) if len(day_sum) and S['net'].sum() != 0 else None
    out['最好日笔数'] = int((S['d'] == top_day).sum()) if top_day else 0
    out['最好日均值'] = float(S.loc[S['d'] == top_day, 'net'].mean()) if top_day else None
    ex_day = S[S['d'] != top_day]['net']
    out['剔最好日每笔'] = float(ex_day.mean()) if len(ex_day) else None
    ex_2024 = S[~S['d'].str.startswith('2024')]['net']
    out['剔2024每笔'] = float(ex_2024.mean()) if len(ex_2024) else None
    if len(net) >= 20:
        k = max(1, int(np.ceil(len(net) * 0.05)))
        idx = np.argsort(net)[k:]
        out['剔最好5pct每笔'] = float(net[idx].mean())
    else:
        out['剔最好5pct每笔'] = None
    return out


def main():
    t0 = time.time()
    inst = pd.read_parquet(os.path.join(DB, 'instruments.parquet'),
                           columns=['code', 'name', 'board', 'is_delisted'])
    inst = inst[inst['board'] != '北交所'].reset_index(drop=True)
    codes = inst['code'].tolist()
    name_map = dict(zip(inst['code'], inst['name']))
    print(f'股票池 {len(codes)} 只（剔北交所，含退市，不剔ST）', flush=True)

    agg = dict(old_sig=0, new_sig=0, add_84=0, add_other=0, rem_0=0, rem_other=0,
               red_cut=0, old_raw=0, new_raw=0, raw_add_84_v=0, raw_add_other_v=0,
               raw_rem_0_v=0, raw_rem_other_v=0, raw_red_cut=0,
               old_keep=0, new_keep=0, new_keep_add84=0, new_keep_addother=0,
               old_keep_rem0=0)
    rows_old, rows_new = [], []
    done = 0
    with Pool(4) as p:
        for res in p.imap_unordered(one_stock, codes, chunksize=25):
            done += 1
            if res is None:
                continue
            st, ro, rn = res
            for k in agg:
                agg[k] += st.get(k, 0)
            rows_old.extend(ro)
            rows_new.extend(rn)
            if done % 500 == 0:
                print(f'  {done}/{len(codes)}  {time.time() - t0:.0f}s', flush=True)

    Vo = pd.DataFrame(rows_old)
    Vn = pd.DataFrame(rows_new)
    for V in (Vo, Vn):
        V['name'] = V['code'].map(name_map)

    so = summarize(Vo)
    sn = summarize(Vn)

    os.makedirs(OUT, exist_ok=True)
    Vo.sort_values(['date', 'code']).to_csv(
        os.path.join(OUT, '旧口径_考试版_信号明细.csv'), index=False, encoding='utf-8-sig')
    Vn.sort_values(['date', 'code']).to_csv(
        os.path.join(OUT, '口径E_信号明细.csv'), index=False, encoding='utf-8-sig')

    res = dict(
        generated_at=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        db=DB, data_end=str(pd.read_parquet(f'{DB}/inputs/trading_calendar.parquet')['trade_date'].max().date()),
        params=dict(warmup=WARMUP, cost=COST, kpos=KPOS, hold=HOLD,
                    sell_postpone=SELL_POSTPONE, cross=CROSS,
                    k_rules='收阳线; 前60日无涨停; 实体0~8%; 上影<=实体1/4; 跳空±1%; 涨幅3%~8%'),
        brick_level=agg,
        old=so, new=sn,
        diff=dict(
            笔数=sn['笔数'] - so['笔数'],
            胜=sn['胜'] - so['胜'],
            负=sn['负'] - so['负'],
            胜率_pp=(sn['胜率'] - so['胜率']) * 100,
            每笔净_pp=(sn['每笔净'] - so['每笔净']) * 100,
            最大连亏=sn['最大连亏'] - so['最大连亏'],
            待结算=sn['待结算'] - so['待结算'],
        ),
    )
    with open(os.path.join(OUT, '对比结果.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f'用时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
