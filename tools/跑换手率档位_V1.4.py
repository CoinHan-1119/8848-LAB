# -*- coding: utf-8 -*-
"""换手率档位 V1.4 回测脚本（版本名 V2.2-K4a-V1a-Z0a-M0a-C1a）

口径按 method/换手率档位_测试规格_V1.4.md：
- 基线 V2.1-K4a-V0a-Z0a-M0a-C1a：砖柱上穿 84 + 收阳线 + 前 60 日无涨停 + 涨幅 <=8% + 上影 <= 实体一半
- 换手率：daily_raw.turnover_pct（复权前），仅 turnover_status=="ok" 且 >0
- 剔除：停牌、一字板（H==L 视同停牌）、北交所；不剔 ST、保留退市股
- 预热 250 根（每股剔除后有效交易日）
- 档位：U=MAX(短,长)、L=MIN(短,长)
  红 TURN>2.5U；橘 1.5U<TURN<=2.5U；黄 U<TURN<=1.5U；青 L<TURN<=U；绿 TURN<=L
- 成交：T+1 开盘买；事件研究 k=1/3/5（T+1+k 开盘卖）；实际持仓 C1a 持 3 天
- 成本：主表 0.213%，对照 0.288%
- 样本：2019-01-02 ~ 2026-12-17；选参窗 2019~2023；考试窗 2024~2026
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from brick_lib import DB, brick_series  # noqa: E402

OUT_DATA = os.path.join(ROOT, 'charts', 'data')
OUT_CHART = os.path.join(ROOT, 'charts')
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_CHART, exist_ok=True)

START = np.datetime64('2019-01-02')
END = np.datetime64('2026-12-17')
IS_END = np.datetime64('2023-12-31')
OOS_START = np.datetime64('2024-01-01')
WARMUP = 250
COST_MAIN = 0.00213
COST_ALT = 0.00288
HORIZONS = (1, 3, 5)
SELL_POSTPONE = 10
LIMIT_TOL = 0.005
CROSS = 84.0
TIERS = ['红', '橘', '黄', '青', '绿']
COMBO_MA = [(3, 10), (5, 10), (5, 20), (10, 20)]
COMBO_TH = [(1.3, 2.0), (1.5, 2.5), (2.0, 3.0)]


def load_calendar():
    p = os.path.join(DB, 'inputs', 'trading_calendar.parquet')
    cal = pd.read_parquet(p)['trade_date'].astype('datetime64[ns]').sort_values().values
    cal = cal[(cal >= START) & (cal <= END)]
    return cal


def aligned_arrays(q, r, cal):
    """把个股 raw/qfq 对齐到样本交易日历，返回数组字典。"""
    if len(q) != len(r):
        return None
    L = len(cal)
    out = {k: np.full(L, np.nan, dtype=float) for k in
           ['raw_open', 'raw_high', 'raw_low', 'raw_close', 'raw_pre_close', 'limit_pct',
            'qfq_open', 'qfq_high', 'qfq_low', 'qfq_close', 'turnover_pct']}
    for k in ['tradable', 'is_suspended', 'limit_up', 'limit_down']:
        out[k] = np.zeros(L, dtype=bool)
    out['turnover_status'] = np.full(L, '', dtype=object)
    dates = r['date'].values.astype('datetime64[ns]')
    idx = np.searchsorted(cal, dates)
    idx_clip = np.minimum(idx, L - 1)
    match = (idx < L) & (cal[idx_clip] == dates)
    if not match.any():
        return None
    ii = idx[match]
    rr = r.iloc[np.flatnonzero(match)]
    qq = q.iloc[np.flatnonzero(match)]
    out['raw_open'][ii] = rr['open'].values.astype(float)
    out['raw_high'][ii] = rr['high'].values.astype(float)
    out['raw_low'][ii] = rr['low'].values.astype(float)
    out['raw_close'][ii] = rr['close'].values.astype(float)
    out['raw_pre_close'][ii] = rr['pre_close'].values.astype(float)
    out['limit_pct'][ii] = rr['limit_pct'].values.astype(float)
    out['tradable'][ii] = rr['tradable'].values.astype(bool)
    out['is_suspended'][ii] = rr['is_suspended'].values.astype(bool)
    out['limit_up'][ii] = rr['limit_up'].values.astype(bool)
    out['limit_down'][ii] = rr['limit_down'].values.astype(bool)
    out['qfq_open'][ii] = qq['qfq_open'].values.astype(float)
    out['qfq_high'][ii] = qq['qfq_high'].values.astype(float)
    out['qfq_low'][ii] = qq['qfq_low'].values.astype(float)
    out['qfq_close'][ii] = qq['qfq_close'].values.astype(float)
    out['turnover_pct'][ii] = rr['turnover_pct'].values.astype(float)
    out['turnover_status'][ii] = rr['turnover_status'].astype(str).values
    return out


def limit_flags(al):
    """开盘涨停/跌停、可买/可卖（一字板 H==L 视同停牌）。"""
    raw_open = al['raw_open']
    raw_high = al['raw_high']
    raw_low = al['raw_low']
    pc = al['raw_pre_close']
    lp = al['limit_pct']
    qo = al['qfq_open']
    row_valid = (al['tradable'] & (~al['is_suspended'])
                 & np.isfinite(raw_open) & (raw_open > 0)
                 & np.isfinite(raw_high) & np.isfinite(raw_low)
                 & (raw_high != raw_low)
                 & np.isfinite(qo) & (qo > 0))
    up = np.zeros(len(raw_open), dtype=bool)
    dn = np.zeros(len(raw_open), dtype=bool)
    with np.errstate(invalid='ignore'):
        lim = np.isfinite(lp) & (lp > 0) & np.isfinite(pc) & (pc > 0)
        up_px = np.round(pc * (1.0 + lp), 2)
        dn_px = np.round(pc * (1.0 - lp), 2)
        up = row_valid & lim & np.isfinite(up_px) & (raw_open >= up_px - LIMIT_TOL)
        dn = row_valid & lim & np.isfinite(dn_px) & (raw_open <= dn_px + LIMIT_TOL)
    return row_valid, up, dn


def series_signals(q, r, mask, code, include_turnover):
    """在给定有效行掩码上算砖柱、K4a、250 预热、换手率均线。"""
    idx = np.flatnonzero(mask)
    if len(idx) < WARMUP + 5:
        return None
    qq = q.iloc[idx]
    rr = r.iloc[idx]
    ch = qq['qfq_high'].values.astype(float)
    cl = qq['qfq_low'].values.astype(float)
    cc = qq['qfq_close'].values.astype(float)
    b = brick_series(ch, cl, cc)
    if np.all(np.isnan(b)):
        return None
    prev = np.r_[np.nan, b[:-1]]
    cross = np.isfinite(b) & np.isfinite(prev) & (b >= CROSS) & (prev < CROSS)
    ro = rr['open'].values.astype(float)
    rh = rr['high'].values.astype(float)
    rc = rr['close'].values.astype(float)
    rpc = rr['pre_close'].values.astype(float)
    lu = rr['limit_up'].values.astype(bool)
    n = len(idx)
    ar = np.arange(n)
    body = rc - ro
    upper = rh - rc
    with np.errstate(invalid='ignore', divide='ignore'):
        gain = rc / rpc - 1.0
    cs = np.r_[0, np.cumsum(lu.astype(np.int32))]
    lu60 = np.full(n, 1, dtype=np.int32)
    if n > 60:
        lu60[60:] = cs[60:n] - cs[0:n - 60]
    k4 = ((rc > ro) & (gain <= 0.08) & (upper <= 0.5 * body) & (lu60 == 0)
          & np.isfinite(rc) & np.isfinite(ro) & np.isfinite(rh) & np.isfinite(rpc)
          & np.isfinite(body) & (body > 0))
    dates = rr['date'].values.astype('datetime64[ns]')
    sig = cross & k4 & (ar >= WARMUP) & (dates >= START) & (dates <= END)
    si = np.flatnonzero(sig)
    if si.size == 0:
        return None
    out = pd.DataFrame({
        'code': code,
        'date': dates[si],
        'full_idx': idx[si],
    })
    if include_turnover:
        turn = rr['turnover_pct'].values.astype(float)
        ts = pd.Series(turn)
        out['turnover_pct'] = turn[si]
        for w in (3, 5, 10, 20):
            out[f'ma{w}'] = ts.rolling(w).mean().values[si]
    return out


def execution(df, al, cal):
    """对信号做 T+1 开盘买、T+1+k 开盘卖（k=1/3/5），带停牌/涨跌停顺延。"""
    n = len(df)
    p = np.searchsorted(cal, df['date'].values.astype('datetime64[ns]'))
    L = len(cal)
    row_valid, open_up, open_dn = limit_flags(al)
    buyable = row_valid & (~open_up)
    sellable = row_valid & (~open_dn)
    qfq_open = al['qfq_open']
    res = {}
    for k in HORIZONS:
        status = np.array([''] * n, dtype=object)
        reason = np.array([''] * n, dtype=object)
        gross = np.full(n, np.nan, dtype=float)
        sell_date = np.array([np.datetime64('NaT', 'ns')] * n, dtype='datetime64[ns]')
        for i in range(n):
            pi = int(p[i])
            if pi + 1 >= L:
                status[i] = 'pending_buy'; reason[i] = 'no_next_bar'; continue
            q = pi + 1
            if not buyable[q]:
                status[i] = 'skip_buy'; reason[i] = 'buy_not_possible'; continue
            target = pi + 1 + k
            if target >= L:
                status[i] = 'pending_sell'; reason[i] = 'no_sell_bar'; continue
            found = -1
            for extra in range(SELL_POSTPONE + 1):
                s = target + extra
                if s >= L:
                    break
                if sellable[s]:
                    found = s
                    break
            if found < 0:
                status[i] = 'pending_sell'; reason[i] = 'sell_not_done'; continue
            gross[i] = qfq_open[found] / qfq_open[q] - 1.0
            status[i] = 'settled'; reason[i] = 'ok'
            sell_date[i] = cal[found]
        res[f'gross_{k}'] = gross
        res[f'status_{k}'] = status
        res[f'reason_{k}'] = reason
        res[f'sell_date_{k}'] = sell_date
    return res


def add_returns(df, al, cal, market_sum, market_cnt):
    if df is None or df.empty:
        return df
    ex = execution(df, al, cal)
    for k in HORIZONS:
        df[f'gross_{k}'] = ex[f'gross_{k}']
        df[f'status_{k}'] = ex[f'status_{k}']
        df[f'reason_{k}'] = ex[f'reason_{k}']
        df[f'sell_date_{k}'] = ex[f'sell_date_{k}']
        p = np.searchsorted(cal, df['date'].values.astype('datetime64[ns]'))
        cnt = market_cnt[k][p]
        ms = np.where(cnt > 0, market_sum[k][p] / np.maximum(cnt, 1), np.nan)
        df[f'bench_{k}'] = ms
        df[f'excess_gross_{k}'] = df[f'gross_{k}'] - ms
        for cost, tag in [(COST_MAIN, '0213'), (COST_ALT, '0288')]:
            df[f'net_{k}_{tag}'] = df[f'gross_{k}'] - cost
            df[f'excess_net_{k}_{tag}'] = df[f'excess_gross_{k}'] - cost
    return df


def assign_tier(df, short, long, orange_th, red_th):
    U = np.maximum(df[f'ma{short}'].values, df[f'ma{long}'].values)
    L = np.minimum(df[f'ma{short}'].values, df[f'ma{long}'].values)
    turn = df['turnover_pct'].values
    tier = np.full(len(df), '', dtype=object)
    with np.errstate(invalid='ignore'):
        tier[turn > red_th * U] = '红'
        m = (turn > orange_th * U) & (turn <= red_th * U)
        tier[m] = '橘'
        m = (turn > U) & (turn <= orange_th * U)
        tier[m] = '黄'
        m = (turn > L) & (turn <= U)
        tier[m] = '青'
        tier[turn <= L] = '绿'
    tier[~np.isfinite(U) | ~np.isfinite(L) | ~np.isfinite(turn) | (U <= 0) | (L <= 0)] = '无'
    return tier


def window_mask(dates, window):
    d = pd.to_datetime(pd.Series(dates)).values
    if window == 'all':
        return (d >= START) & (d <= END)
    if window == 'is':
        return (d >= START) & (d <= IS_END)
    if window == 'oos':
        return (d >= OOS_START) & (d <= END)
    raise ValueError(window)


def agg_one(sub, k, cost_tag, tier_name, window, combo='default'):
    n_sig = len(sub)
    gross = sub[f'gross_{k}'].values
    settled = np.isfinite(gross)
    n_set = int(settled.sum())
    status = sub[f'status_{k}'].values
    n_skip = int((status == 'skip_buy').sum())
    n_pend = int(((status == 'pending_buy') | (status == 'pending_sell')).sum())
    net = gross[settled] - (COST_MAIN if cost_tag == '0213' else COST_ALT)
    if n_set:
        win = float((net > 0).mean())
        false = float((net <= 0).mean())
        g_mean = float(np.mean(gross[settled]))
        n_mean = float(np.mean(net))
        n_med = float(np.median(net))
    else:
        win = false = g_mean = n_mean = n_med = np.nan
    ex_net = sub[f'excess_net_{k}_{cost_tag}'].values
    ex_gross = sub[f'excess_gross_{k}'].values
    ok = np.isfinite(ex_net) & np.isfinite(ex_gross)
    if ok.sum():
        tmp = pd.DataFrame({'date': sub['date'].values[ok], 'en': ex_net[ok], 'eg': ex_gross[ok]})
        dg = tmp.groupby('date').agg(en=('en', 'mean'), eg=('eg', 'mean'), en_sum=('en', 'sum'))
        N = len(dg)
        if N > 1:
            en_mean = float(dg['en'].mean())
            en_std = float(dg['en'].std(ddof=1))
            en_t = float(en_mean / (en_std / np.sqrt(N))) if en_std > 0 else np.nan
            eg_mean = float(dg['eg'].mean())
            eg_std = float(dg['eg'].std(ddof=1))
            eg_t = float(eg_mean / (eg_std / np.sqrt(N))) if eg_std > 0 else np.nan
        else:
            en_mean = float(dg['en'].mean()) if N else np.nan
            en_std = np.nan; en_t = np.nan
            eg_mean = float(dg['eg'].mean()) if N else np.nan
            eg_std = np.nan; eg_t = np.nan
        tot = dg['en_sum'].sum()
        best_share = float(dg['en_sum'].max() / tot) if tot != 0 else np.nan
    else:
        N = 0; en_mean = en_std = en_t = eg_mean = eg_std = eg_t = best_share = np.nan
    return dict(combo=combo, window=window, tier=tier_name, k=k, cost=cost_tag,
                signal_count=n_sig, settled_count=n_set, buy_skip=n_skip, pending=n_pend,
                win_rate=win, false_signal_rate=false, gross_mean=g_mean,
                net_mean=n_mean, net_median=n_med,
                daily_N=N, daily_gross_excess_mean=eg_mean, daily_gross_excess_t=eg_t,
                daily_net_excess_mean=en_mean, daily_net_excess_std=en_std,
                daily_net_excess_t=en_t, best_day_share=best_share)


def summarize_tiers(df, tier_col, window, combo, k=3, cost_tags=('0213', '0288')):
    rows = []
    m = window_mask(df['date'].values, window)
    d = df[m].copy()
    for tag in cost_tags:
        for tier in TIERS:
            sub = d[d[tier_col] == tier]
            rows.append(agg_one(sub, k, tag, tier, window, combo))
        # 过均线合计（红+橘+黄）与全部
        sub = d[d[tier_col].isin(['红', '橘', '黄'])]
        rows.append(agg_one(sub, k, tag, '过均线合计', window, combo))
        rows.append(agg_one(d, k, tag, '全部', window, combo))
    return rows


def make_charts(main_df, year_df, sens_df, default_combo='5/20_1.5/2.5'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # 中文字体
    for fp in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
               '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc']:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Serif CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 1) 五档净超额 k=1/3/5（主成本 0.213，all 窗口）
    d = main_df[(main_df['window'] == 'all') & (main_df['cost'] == '0213')
                & (main_df['tier'].isin(TIERS))].copy()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(TIERS)); w = 0.26
    for i, k in enumerate(HORIZONS):
        vals = [d[(d['tier'] == t) & (d['k'] == k)]['daily_net_excess_mean'].values for t in TIERS]
        vals = [float(v[0]) * 100 if len(v) and np.isfinite(v[0]) else np.nan for v in vals]
        ax.bar(x + (i - 1) * w, vals, width=w, label=f'k={k}')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(TIERS)
    ax.set_ylabel('日均净超额 (%)')
    ax.set_title('换手率五档 · 按信号日聚合日均净超额（成本 0.213%，全样本）')
    ax.legend()
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_CHART, '换手率档位_五档净超额_V1.4.svg'))
    plt.close(fig)

    # 2) 分年（k=3 实际持仓，主成本 0.213，全部档位）
    d2 = year_df[(year_df['cost'] == '0213') & (year_df['tier'].isin(TIERS))].copy()
    years = sorted(d2['year'].unique())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(years)); w = 0.16
    for i, t in enumerate(TIERS):
        vals = []
        for y in years:
            v = d2[(d2['year'] == y) & (d2['tier'] == t)]['daily_net_excess_mean'].values
            vals.append(float(v[0]) * 100 if len(v) and np.isfinite(v[0]) else np.nan)
        ax.bar(x + (i - 2) * w, vals, width=w, label=t)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel('日均净超额 (%)')
    ax.set_title('换手率五档 · 分年日均净超额（k=3，成本 0.213%）')
    ax.legend(ncol=5, fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_CHART, '换手率档位_分年净超额_V1.4.svg'))
    plt.close(fig)

    # 3) 参数敏感性（k=3 实际持仓，主成本 0.213，选参窗）
    d3 = sens_df[(sens_df['cost'] == '0213') & (sens_df['window'] == 'is')
                 & (sens_df['tier'].isin(TIERS))].copy()
    combos = []
    for s, l in COMBO_MA:
        for o, r in COMBO_TH:
            combos.append(f'{s}/{l}_{o}/{r}')
    mat = np.full((len(combos), len(TIERS)), np.nan)
    for ci, c in enumerate(combos):
        for ti, t in enumerate(TIERS):
            v = d3[(d3['combo'] == c) & (d3['tier'] == t)]['daily_net_excess_mean'].values
            if len(v) and np.isfinite(v[0]):
                mat[ci, ti] = v[0] * 100
    fig, ax = plt.subplots(figsize=(9, 6))
    vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1
    im = ax.imshow(mat, cmap='RdYlGn', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(np.arange(len(TIERS))); ax.set_xticklabels(TIERS)
    ax.set_yticks(np.arange(len(combos))); ax.set_yticklabels(combos, fontsize=8)
    for i in range(len(combos)):
        for j in range(len(TIERS)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_title('换手率档位 · 参数敏感性 日均净超额 (%)（k=3，成本 0.213%，2019–2023）')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_CHART, '换手率档位_参数敏感性_V1.4.svg'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 只股票（调试）')
    ap.add_argument('--no-charts', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    inst = pd.read_parquet(os.path.join(DB, 'instruments.parquet'),
                           columns=['code', 'name', 'board', 'is_delisted'])
    inst = inst[inst['board'] != '北交所'].reset_index(drop=True)
    if args.limit:
        inst = inst.head(args.limit).reset_index(drop=True)
    codes = inst['code'].tolist()
    name_map = dict(zip(inst['code'], inst['name']))
    cal = load_calendar()
    L = len(cal)
    print(f'数据：{DB}')
    print(f'股票池：{len(codes)} 只（剔北交所，含退市；不剔 ST）；日历 {len(cal)} 天 '
          f'{cal[0]}~{cal[-1]}', flush=True)

    market_sum = {k: np.zeros(L, dtype=float) for k in HORIZONS}
    market_cnt = {k: np.zeros(L, dtype=np.int64) for k in HORIZONS}
    base_parts = []
    test_parts = []
    diag = {}  # year -> counts
    excluded_stocks = set()

    for ci, code in enumerate(codes):
        q = pd.read_parquet(os.path.join(DB, 'daily_qfq', f'{code}.parquet'))
        r = pd.read_parquet(os.path.join(DB, 'daily_raw', f'{code}.parquet'))
        if len(q) != len(r):
            continue
        al = aligned_arrays(q, r, cal)
        if al is None:
            continue
        row_valid, open_up, open_dn = limit_flags(al)
        buyable = row_valid & (~open_up)
        sellable = row_valid & (~open_dn)

        # 基准全市场等权（不要求换手率、不要求 K4a；T+1 开盘买、T+1+k 开盘卖）
        for k in HORIZONS:
            if L - 1 - k <= 0:
                continue
            p = np.arange(0, L - 1 - k)
            qidx = p + 1
            sidx = p + 1 + k
            m = buyable[qidx] & sellable[sidx]
            if m.any():
                g = al['qfq_open'][sidx[m]] / al['qfq_open'][qidx[m]] - 1.0
                market_sum[k][p[m]] += g
                market_cnt[k][p[m]] += 1

        # 有效行掩码（原始行）
        raw_high = r['high'].values.astype(float)
        raw_low = r['low'].values.astype(float)
        base_mask = (r['tradable'].values.astype(bool)
                     & (~r['is_suspended'].values.astype(bool))
                     & q['qfq_close'].notna().values & q['qfq_high'].notna().values
                     & np.isfinite(raw_high) & np.isfinite(raw_low)
                     & (raw_high != raw_low))
        turn_ok = ((r['turnover_status'].astype(str).values == 'ok')
                   & np.isfinite(r['turnover_pct'].values.astype(float))
                   & (r['turnover_pct'].values.astype(float) > 0))
        test_mask = base_mask & turn_ok

        # 换手率缺失诊断（按年）
        years = pd.to_datetime(r['date']).dt.year.values
        bv = base_mask
        if bv.any():
            for y in np.unique(years[bv]):
                m_y = bv & (years == y)
                m_ok = m_y & turn_ok
                n_b = int(m_y.sum()); n_ok = int(m_ok.sum()); n_ex = n_b - n_ok
                dd = diag.setdefault(int(y), dict(base_rows=0, ok_rows=0, excl_rows=0))
                dd['base_rows'] += n_b; dd['ok_rows'] += n_ok; dd['excl_rows'] += n_ex
            if (bv & (~turn_ok)).any():
                excluded_stocks.add(code)

        # 基线 V2.1-K4a（不要求换手率）
        bs = series_signals(q, r, base_mask, code, include_turnover=False)
        if bs is not None and len(bs):
            bs = add_returns(bs, al, cal, market_sum, market_cnt)
            base_parts.append(bs)
        # 测试信号：K4a + 换手率有效
        ts = series_signals(q, r, test_mask, code, include_turnover=True)
        if ts is not None and len(ts):
            ts = add_returns(ts, al, cal, market_sum, market_cnt)
            test_parts.append(ts)
        if (ci + 1) % 500 == 0:
            print(f'  进度 {ci + 1}/{len(codes)}，基线 {sum(len(x) for x in base_parts):,}，'
                  f'测试 {sum(len(x) for x in test_parts):,}，{time.time() - t0:.0f}s', flush=True)

    base = pd.concat(base_parts, ignore_index=True) if base_parts else pd.DataFrame()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    print(f'完成读取：基线信号 {len(base):,}，测试信号 {len(test):,}，用时 {time.time() - t0:.0f}s', flush=True)

    # 诊断表
    diag_rows = []
    for y in sorted(diag):
        d = diag[y]
        diag_rows.append(dict(year=y, base_valid_rows=d['base_rows'], turnover_ok_rows=d['ok_rows'],
                              excluded_rows=d['excl_rows'],
                              excluded_pct=(d['excl_rows'] / d['base_rows'] * 100.0) if d['base_rows'] else np.nan))
    pd.DataFrame(diag_rows).to_csv(os.path.join(OUT_DATA, '换手率缺失诊断_V1.4.csv'),
                                   index=False, encoding='utf-8-sig')
    print(f'换手率缺失涉及股票数：{len(excluded_stocks)}', flush=True)

    # 基线表
    base_rows = []
    for tag in ('0213', '0288'):
        for k in HORIZONS:
            base_rows.append(agg_one(base, k, tag, '基线V2.1-K4a', 'all', 'baseline'))
    base_res = pd.DataFrame(base_rows)
    base_res.to_csv(os.path.join(OUT_DATA, '换手率档位_基线_V1.4.csv'), index=False, encoding='utf-8-sig')

    # 默认参数
    test['tier_default'] = assign_tier(test, 5, 20, 1.5, 2.5)
    n_nan = int((test['tier_default'] == '无').sum())
    print(f'默认档位无法归类信号数：{n_nan}', flush=True)

    # 主结果（默认参数，all/is/oos，k=1/3/5，两成本）
    main_rows = []
    for window in ('all', 'is', 'oos'):
        for k in HORIZONS:
            main_rows.extend(summarize_tiers(test, 'tier_default', window, 'default', k=k))
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(os.path.join(OUT_DATA, '换手率档位_主结果_V1.4.csv'), index=False, encoding='utf-8-sig')

    # 五档净超额 CSV（all 窗口，主成本/对照成本）
    five = main_df[(main_df['window'] == 'all') & (main_df['tier'].isin(TIERS))].copy()
    five.to_csv(os.path.join(OUT_DATA, '换手率档位_五档净超额_V1.4.csv'), index=False, encoding='utf-8-sig')

    # 分年（默认参数，k=3，all 窗口，按年×档位×成本）
    test['year'] = pd.to_datetime(test['date']).dt.year
    year_rows = []
    for y in sorted(test['year'].unique()):
        sub_y = test[test['year'] == y].copy()
        for tag in ('0213', '0288'):
            for tier in TIERS:
                sub = sub_y[sub_y['tier_default'] == tier]
                r = agg_one(sub, 3, tag, tier, 'all', 'default')
                r['year'] = int(y)
                year_rows.append(r)
    year_df = pd.DataFrame(year_rows)
    year_df.to_csv(os.path.join(OUT_DATA, '换手率档位_分年_V1.4.csv'), index=False, encoding='utf-8-sig')

    # 12 组敏感性（选参窗 2019-2023，k=3，两成本）
    sens_rows = []
    for s, l in COMBO_MA:
        for o, rth in COMBO_TH:
            cname = f'{s}/{l}_{o}/{rth}'
            test['tier_tmp'] = assign_tier(test, s, l, o, rth)
            for tag in ('0213', '0288'):
                for window in ('is',):
                    for tier in TIERS + ['全部']:
                        if tier == '全部':
                            sub = test[window_mask(test['date'].values, window)]
                        else:
                            sub = test[window_mask(test['date'].values, window) & (test['tier_tmp'] == tier)]
                        rr = agg_one(sub, 3, tag, tier, window, cname)
                        sens_rows.append(rr)
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(OUT_DATA, '换手率档位_敏感性_V1.4.csv'), index=False, encoding='utf-8-sig')

    # 默认组考试窗 + 选参窗（已在 main_df）；补默认组选参窗汇总
    # 参数依赖判定（k=3，主成本 0.213，选参窗）
    s213 = sens_df[(sens_df['cost'] == '0213') & (sens_df['window'] == 'is')
                   & (sens_df['tier'].isin(TIERS))]
    combos = []
    for s, l in COMBO_MA:
        for o, rth in COMBO_TH:
            combos.append(f'{s}/{l}_{o}/{rth}')
    sign_flip = {}
    mono_flags = {}
    red_green = {}
    for tier in TIERS:
        vals = []
        for c in combos:
            v = s213[(s213['combo'] == c) & (s213['tier'] == tier)]['daily_net_excess_mean'].values
            vals.append(v[0] if len(v) else np.nan)
        vals = np.array(vals, dtype=float)
        sign_flip[tier] = bool((np.nansum(vals > 0) > 0) and (np.nansum(vals < 0) > 0))
    for c in combos:
        vals = {}
        for tier in TIERS:
            v = s213[(s213['combo'] == c) & (s213['tier'] == tier)]['daily_net_excess_mean'].values
            vals[tier] = float(v[0]) if len(v) else np.nan
        arr = np.array([vals[t] for t in TIERS])
        ok = np.all(np.isfinite(arr)) and np.all(np.diff(arr) <= 1e-12) and (arr[0] > arr[-1])
        mono_flags[c] = bool(ok)
        red_green[c] = vals['红'] - vals['绿'] if np.isfinite(vals['红']) and np.isfinite(vals['绿']) else np.nan
    rg_vals = np.array(list(red_green.values()), dtype=float)
    rg_same = bool(np.all(rg_vals > 0) or np.all(rg_vals < 0))
    param_dep = bool(any(sign_flip.values()) or (sum(mono_flags.values()) != len(combos))
                     or (not rg_same))

    # 判定（k=5，默认参数，双口径）
    def get_row(df, window, tier, k, cost):
        r = df[(df['window'] == window) & (df['tier'] == tier) & (df['k'] == k) & (df['cost'] == cost)]
        return r.iloc[0] if len(r) else None

    judge = {}
    for cost in ('0213', '0288'):
        r_all = get_row(main_df, 'all', '全部', 5, cost)
        r_oos = get_row(main_df, 'oos', '全部', 5, cost)
        tier_rows = [get_row(main_df, 'all', t, 5, cost) for t in TIERS]
        arr = np.array([float(x['daily_net_excess_mean']) if x is not None else np.nan for x in tier_rows])
        mono = bool(np.all(np.isfinite(arr)) and np.all(np.diff(arr) <= 1e-12) and (arr[0] > arr[-1]))
        rule1 = bool(r_all is not None and r_all['daily_gross_excess_mean'] > 0
                     and r_all['daily_gross_excess_t'] >= 2
                     and r_oos is not None and r_oos['daily_gross_excess_mean'] > 0)
        rule2 = mono
        rule3 = bool(r_all is not None and r_all['daily_net_excess_mean'] > 0)
        judge[cost] = dict(rule1=rule1, rule2=rule2, rule3=rule3,
                           pass_all=bool(rule1 and rule2 and rule3),
                           k5_gross_excess_mean=float(r_all['daily_gross_excess_mean']) if r_all is not None else None,
                           k5_gross_t=float(r_all['daily_gross_excess_t']) if r_all is not None else None,
                           k5_net_excess_mean=float(r_all['daily_net_excess_mean']) if r_all is not None else None,
                           k5_net_t=float(r_all['daily_net_excess_t']) if r_all is not None else None,
                           oos_k5_gross_excess_mean=float(r_oos['daily_gross_excess_mean']) if r_oos is not None else None,
                           mono=mono, tier_k5=[float(x) for x in arr])
    # 双口径
    if judge['0213']['pass_all'] and judge['0288']['pass_all']:
        final = '活'
    elif judge['0213']['pass_all'] and not judge['0288']['pass_all']:
        final = '成本敏感，不算过'
    else:
        final = '死'

    summary = dict(
        generated_at=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        data_db=DB, stock_count=len(codes), calendar_days=int(L),
        baseline_signals=int(len(base)),
        test_signals=int(len(test)),
        tier_nan=n_nan,
        missing_turnover_stocks=len(excluded_stocks),
        param_dependent=param_dep,
        sign_flip=sign_flip,
        monotonic_12=int(sum(mono_flags.values())),
        red_green_same=rg_same,
        judge=judge,
        final=final,
    )
    with open(os.path.join(OUT_DATA, '换手率档位_汇总_V1.4.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('判定：', json.dumps(judge, ensure_ascii=False), '最终：', final, flush=True)
    print('参数依赖：', param_dep, '单调组数：', int(sum(mono_flags.values())), '/12', flush=True)

    if not args.no_charts and len(main_df) and len(year_df) and len(sens_df):
        try:
            make_charts(main_df, year_df, sens_df)
            print('图表已输出', flush=True)
        except Exception as e:
            print('画图失败：', repr(e), flush=True)
    print(f'全部完成，用时 {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
