# -*- coding: utf-8 -*-
"""砖柱指标 + 信号 + 可成交性 + 费用（单文件，避免多脚本漂移）"""
import os
import numpy as np
import pandas as pd

# 数据目录：默认用本机路径，换机器时设环境变量 FS_DB 指向同一份 data_lib 即可
DB = os.environ.get(
    'FS_DB',
    '/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.3/A股回测数据库_V1.2')
PANEL_START = pd.Timestamp('2017-06-01')
SIG_START = pd.Timestamp('2019-01-01')
SIG_END = pd.Timestamp('2026-12-17')
STAMP_CUT = pd.Timestamp('2023-08-28')

COMM_RATE = 0.00025
COMM_MIN = 5.0
TRANSFER_RATE = 0.00001
SLIP = 0.001
NOTIONAL = 200000.0


def sma_tdx(x, n, m):
    x = np.asarray(x, dtype=float)
    y = np.full_like(x, np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if valid.size == 0:
        return y
    s = valid[0]
    prev = x[s]
    y[s] = prev
    for i in range(s + 1, len(x)):
        prev = (m * x[i] + (n - m) * prev) / n
        y[i] = prev
    return y


def brick_series(h, l, c):
    hhv4 = pd.Series(h).rolling(4).max().values
    llv4 = pd.Series(l).rolling(4).min().values
    rng = hhv4 - llv4
    with np.errstate(invalid='ignore', divide='ignore'):
        v1 = (hhv4 - c) / rng * 100 - 90
        v3 = (c - llv4) / rng * 100
    v2 = sma_tdx(v1, 4, 1) + 100
    v4 = sma_tdx(v3, 6, 1)
    v5 = sma_tdx(v4, 6, 1) + 100
    v6 = v5 - v2
    b = np.where(v6 > 4, v6 - 4, 0.0)
    b[np.isnan(v6)] = np.nan
    return b


def _rolling_prior_argmax_vol(vol5, c, n):
    """上一个 60 日高点（窗口 [i-120, i-60]）处的 5 日均量"""
    out = np.full(n, np.nan)
    if n <= 120:
        return out
    sw = np.lib.stride_tricks.sliding_window_view(c[:-60], 61)   # 起点 0..n-61
    seg_cnt = sw.shape[0]
    for i in range(120, n):
        start = i - 120
        if start >= seg_cnt:
            break
        k = start + int(np.argmax(sw[start]))
        out[i] = vol5[k]
    return out


def build_stock(code, cal, cal_idx_pos, is_bse=False):
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet')
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet')
    ok = r['tradable'].values & q['qfq_close'].notna().values & q['qfq_high'].notna().values
    d = q.loc[ok].reset_index(drop=True)
    rr = r.loc[ok].reset_index(drop=True)
    if len(d) < 130:
        return None, None, None

    c = d['qfq_close'].values.astype(float)
    h = d['qfq_high'].values.astype(float)
    l = d['qfq_low'].values.astype(float)
    o = d['qfq_open'].values.astype(float)
    ro = rr['open'].values.astype(float)
    pc = rr['pre_close'].values.astype(float)
    lp = rr['limit_pct'].values.astype(float)
    vol = rr['volume'].values.astype(float)
    dates = d['date'].values.astype('datetime64[ns]')
    n = len(c)
    ar = np.arange(n)

    breadth = None
    if not is_bse:
        breadth = (dates, (rr['close'].values > rr['pre_close'].values),
                   np.ones(n, dtype=np.int8))

    b = brick_series(h, l, c)
    if np.all(np.isnan(b)):
        return None, None, breadth
    prevb = np.r_[np.nan, b[:-1]]
    aa = b > prevb
    red = (b > 0) & aa

    new_run = red & ~np.r_[False, red[:-1]]
    run_id = np.cumsum(new_run)
    run_start = np.maximum.accumulate(np.where(new_run, ar, -1))

    cross = (b > 84) & (prevb <= 84)
    cross_valid = cross & np.r_[False, aa[:-1]]
    cidx = pd.Series(np.where(cross_valid, ar, -1), index=run_id).groupby(level=0).cummax().values
    pos = np.where(cidx >= 0, ar - cidx + 1, 0)

    slope = np.full(n, np.nan)
    slope_b = np.full(n, np.nan)
    m = red & (cidx >= 0) & (ar > run_start)
    ds = (ar[m] - run_start[m]).astype(float)
    slope[m] = (b[m] - b[run_start[m]]) / ds
    start_bottom = prevb[np.maximum(run_start[m] - 1, 0)]
    slope_b[m] = (prevb[m] - start_bottom) / ds

    # ---------- 过滤器 ----------
    vol5 = pd.Series(vol).rolling(5).mean().values
    vol20 = pd.Series(vol).rolling(20).mean().values
    ma20 = pd.Series(c).rolling(20).mean().values
    ma60 = pd.Series(c).rolling(60).mean().values
    ret60 = c / pd.Series(c).shift(60).values - 1
    ret5 = c / pd.Series(c).shift(5).values - 1
    high60 = pd.Series(c).rolling(60).max().values

    def f1_trig(x):
        return (ret60 > x) & (vol5 > 1.5 * vol20) & (ret5 < 0.03)

    prev_pk = _rolling_prior_argmax_vol(vol5, c, n)
    f2_t = (c >= high60 - 1e-9) & (vol5 < prev_pk)

    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    heavy = vol > 1.5 * vol20
    drop = c / pc - 1
    bad = (((upper > 2 * body) & (upper > 0)) | (drop < -0.07)) & heavy
    f3_t = pd.Series(bad.astype(float)).rolling(10).max().fillna(0).values > 0

    prev_ma20 = pd.Series(ma20).shift(1).values
    f4_t = (c < ma20) & ((c < ma60) | (c >= prev_ma20))

    zero = (b == 0)
    nz = np.full(n, 10**9)
    nxt = 10**9
    for i in range(n - 1, -1, -1):
        if zero[i]:
            nxt = i
        nz[i] = nxt
    flag = (b > 140) & (nz < 10**9)
    f5_t = pd.Series(flag.astype(float)).rolling(250, min_periods=1).max().fillna(0).values > 0
    f5_t[:250] = False

    filt = {'F1': f1_trig(0.50), 'F1_30': f1_trig(0.30), 'F1_80': f1_trig(0.80),
            'F2': np.asarray(f2_t, dtype=bool), 'F3': f3_t, 'F4': f4_t, 'F5': f5_t}

    # ---------- 信号 ----------
    keep_i = red & (cidx >= 0) & (pos >= 1) & (pos <= 5) & (ar >= 120)
    keep_i &= (dates >= np.datetime64(SIG_START)) & (dates <= np.datetime64(SIG_END))
    keep_i &= ~rr['is_st'].values
    sig_idx = np.flatnonzero(keep_i)
    if sig_idx.size == 0:
        return None, None, breadth

    def since_last(trig):
        last = np.maximum.accumulate(np.where(trig, ar, -10**9))
        cur = trig[sig_idx]
        dsl = np.where(cur, 0, sig_idx - last[sig_idx])
        return np.where(dsl < 0, 10**6, dsl).astype(int)

    out = pd.DataFrame({
        'code': code, 'date': dates[sig_idx], 'N': pos[sig_idx],
        'brick': b[sig_idx], 'slope': slope[sig_idx], 'slope_b': slope_b[sig_idx],
        'close': c[sig_idx], 'ret60': ret60[sig_idx],
    })
    for k, v in filt.items():
        out['t_' + k] = np.asarray(v)[sig_idx]
        out['s_' + k] = since_last(np.asarray(v, dtype=bool))

    # ---------- 前向成交 ----------
    ci = cal_idx_pos[np.searchsorted(cal, dates[sig_idx])]
    dt_i8 = dates
    for hold in (1, 2):
        bd = np.full(len(out), np.datetime64('NaT'), dtype='datetime64[ns]')
        sd = np.full(len(out), np.datetime64('NaT'), dtype='datetime64[ns]')
        bp = np.full(len(out), np.nan)
        sp = np.full(len(out), np.nan)
        fill = np.zeros(len(out), dtype=bool)
        rsn = np.array([''] * len(out), dtype=object)
        tgt_buy = cal[np.minimum(ci + 1, len(cal) - 1)]
        for k in range(len(out)):
            if ci[k] + 1 + hold >= len(cal):
                rsn[k] = 'no_calendar'; continue
            tb = tgt_buy[k]
            j = np.searchsorted(dt_i8, tb)
            if j >= n or dt_i8[j] != tb:
                rsn[k] = 'buy_suspended'; continue
            if not np.isfinite(ro[j]) or ro[j] <= 0:
                rsn[k] = 'buy_noprice'; continue
            if np.isfinite(lp[j]) and lp[j] > 0:
                up_px = np.round(pc[j] * (1 + lp[j]) + 1e-9, 2)
                if ro[j] >= up_px - 0.005:
                    rsn[k] = 'buy_limitup'; continue
            # 卖：日历 +hold 开盘，遇停牌/跌停顺延
            tgt_sell_i = ci[k] + 1 + hold
            jj = -1
            for extra in range(0, 11):
                if tgt_sell_i + extra >= len(cal):
                    break
                ts = cal[tgt_sell_i + extra]
                j2 = np.searchsorted(dt_i8, ts)
                if j2 >= n or dt_i8[j2] != ts:
                    continue
                if not np.isfinite(ro[j2]) or ro[j2] <= 0:
                    continue
                dn = False
                if np.isfinite(lp[j2]) and lp[j2] > 0:
                    dn_px = np.round(pc[j2] * (1 - lp[j2]) - 1e-9, 2)
                    dn = ro[j2] <= dn_px + 0.005
                if dn:
                    continue
                jj = j2
                break
            if jj < 0:
                # 顺延 10 日仍不可卖：按最后可得收盘强制平仓
                jj = np.searchsorted(dt_i8, cal[min(tgt_sell_i + 10, len(cal) - 1)]) - 1
                jj = min(max(jj, j), n - 1)
                sp[k] = c[jj] * (1 - SLIP)
                sd[k] = dt_i8[jj]
                bp[k] = o[j] * (1 + SLIP)
                bd[k] = tb
                fill[k] = True
                rsn[k] = 'sell_forced'
                continue
            bd[k] = tb
            sd[k] = dt_i8[jj]
            bp[k] = o[j] * (1 + SLIP)
            sp[k] = o[jj] * (1 - SLIP)
            fill[k] = True
            rsn[k] = 'ok'
        # 费用：按 20 万名义本金，整百股
        qty = np.where(fill, np.floor(NOTIONAL / np.where(fill, bp, 1) / 100) * 100, 0)
        amt_b = qty * bp
        amt_s = qty * sp
        comm_b = np.where(fill, np.maximum(amt_b * COMM_RATE, COMM_MIN), 0)
        comm_s = np.where(fill, np.maximum(amt_s * COMM_RATE, COMM_MIN), 0)
        stamp = np.where(fill, amt_s * np.where(sd < np.datetime64(STAMP_CUT), 0.001, 0.0005), 0)
        cost = comm_b + comm_s + (amt_b + amt_s) * TRANSFER_RATE + stamp
        net = np.where(fill, (amt_s - cost - amt_b) / (amt_b + comm_b), np.nan)
        out[f'h{hold}_buy_date'] = bd
        out[f'h{hold}_sell_date'] = sd
        out[f'h{hold}_buy_px'] = bp
        out[f'h{hold}_sell_px'] = sp
        out[f'h{hold}_qty'] = qty
        out[f'h{hold}_fill'] = fill
        out[f'h{hold}_reason'] = rsn
        out[f'h{hold}_net'] = net

    panel = (code, dates[dates >= np.datetime64(PANEL_START)],
             o[dates >= np.datetime64(PANEL_START)].astype(np.float32),
             c[dates >= np.datetime64(PANEL_START)].astype(np.float32))
    return out, panel, breadth


def load_calendar():
    cal = pd.read_parquet(f'{DB}/inputs/trading_calendar.parquet')['trade_date'].values.astype('datetime64[ns]')
    return cal
