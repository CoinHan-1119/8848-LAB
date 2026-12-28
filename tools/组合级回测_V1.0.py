# -*- coding: utf-8 -*-
"""8848 考试版 K6a 组合级净值回测 V1.0

口径（冻结，不随结果调整）：
- 信号：考试版 V1.0-K6a-V0a-Z1c-M0a-C1a 六条（第 3 根红柱上穿 84、前 60 日无涨停、
  信号日阳线、实体 0<值<=8、上影<=实体 1/4、跳空 -1%~+1% 且涨幅 3%~8%）。
  精确买点：今日红砖、昨<=84、今>=84、昨!=0，且为第 3 根红柱。
- 成交：T+1 开盘买、T+4 开盘卖；买入日开盘涨停/停牌不买；卖出日开盘跌停/停牌
  最多顺延 10 个交易日后记待结算，不编价格。
- 资金：本金 4 万，一只 2 万，每 3 个交易日一批（批次不重叠，不临时加批次），
  每批最多 2 只，空仓资金不动。
- 成本：往返 0.213%（含滑点 0.1%）。
- 选股：信号多于 2 只时 A 砖柱值降序 / B 当日涨幅降序 / C 随机抽 2 只（种子 0..19，20 次取均值）。
- 数据：FS_DB 环境变量指定，默认用共享盘最新 V1.3_20261225（截至 2026-12-25）。
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from brick_lib import DB, brick_series

OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

START = pd.Timestamp('2019-01-01')
END = pd.Timestamp('2026-12-25')
WARMUP = 250
KPOS = 3
CROSS = 84.0
HOLD = 3
SELL_POSTPONE = 10
LIMIT_TOL = 0.005
COST = 0.00213          # 用户口径：往返 0.213%
OLD_COST = 0.00288      # 仅用于与考试版周报 3,944 笔基线对账
INIT_CAP = 40000.0
LOT_CAP = 20000.0
N_SEEDS = 20

COLS_Q = ['date', 'qfq_open', 'qfq_high', 'qfq_low', 'qfq_close']
COLS_R = ['date', 'open', 'high', 'close', 'pre_close', 'tradable',
          'limit_pct', 'limit_up']


def signal_one_stock(code):
    """按考试版周报脚本逐字复刻信号与买卖，额外输出砖柱值、涨幅和持仓逐日收盘。"""
    q = pd.read_parquet(f'{DB}/daily_qfq/{code}.parquet', columns=COLS_Q)
    r = pd.read_parquet(f'{DB}/daily_raw/{code}.parquet', columns=COLS_R)
    if len(q) != len(r):
        return [], dict(cmp_weekly=0, cmp_precise=0, cmp_diff=0)
    ok = (r['tradable'].values.astype(bool)
          & q['qfq_close'].notna().values
          & q['qfq_high'].notna().values)
    d = q.loc[ok].reset_index(drop=True)
    rr = r.loc[ok].reset_index(drop=True)
    if len(d) < WARMUP + 5:
        return [], dict(cmp_weekly=0, cmp_precise=0, cmp_diff=0)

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
        return [], dict(cmp_weekly=0, cmp_precise=0, cmp_diff=0)
    prev = np.r_[np.nan, b[:-1]]
    aa = np.isfinite(b) & np.isfinite(prev) & (b > prev)

    # 周报脚本口径（旧）：连续递增段计数
    ccf = aa & ~np.r_[False, aa[:-1]]
    lastcc = np.maximum.accumulate(np.where(ccf, ix, -1))
    kpos = np.where(aa & (lastcc >= 0), ix - lastcc + 1, 0)
    cross_w = np.isfinite(b) & np.isfinite(prev) & (b >= CROSS) & (prev < CROSS)
    mask_w = cross_w & (kpos == KPOS) & (ix >= max(WARMUP, 60))

    # 用户精确买点：今日红砖（b>0 且递增）、昨<=84、今>=84、昨!=0、第 3 根红柱
    red = aa & (b > 0)
    newred = red & ~np.r_[False, red[:-1]]
    lastred = np.maximum.accumulate(np.where(newred, ix, -1))
    rpos = np.where(red & (lastred >= 0), ix - lastred + 1, 0)
    mask_p = (red & np.isfinite(prev)
              & (b >= CROSS) & (prev <= CROSS) & (prev != 0)
              & (rpos == KPOS) & (ix >= max(WARMUP, 60)))

    cmp_stat = dict(cmp_weekly=int(mask_w.sum()), cmp_precise=int(mask_p.sum()),
                    cmp_diff=int((mask_w ^ mask_p).sum()))

    cand = np.flatnonzero(mask_p)
    if cand.size == 0:
        return [], cmp_stat

    # 前 60 个交易日无涨停（库内 limit_up）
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
    sig = cand[keep]
    if sig.size == 0:
        return [], cmp_stat

    rows = []
    for i in sig:
        sig_date = dates[i]
        if not (np.datetime64(START) <= sig_date <= np.datetime64(END)):
            continue
        rec = dict(code=code, date=sig_date, brick=float(b[i]),
                   gain=float(rc[i] / rpc[i] - 1.0),
                   raw_close_sig=float(rc[i]),
                   status=None, reason='',
                   buy_date=np.datetime64('NaT', 'ns'), buy_qfq_open=np.nan,
                   buy_raw_open=np.nan, sell_date=np.datetime64('NaT', 'ns'),
                   sell_qfq_open=np.nan, hold_dates=None, hold_closes=None,
                   gross=np.nan)

        bd = i + 1
        if bd >= n:
            rec.update(status='pending', reason='no_next_bar')
            rows.append(rec)
            continue
        up_px = np.round(rpc[bd] * (1 + lp[bd]), 2) if np.isfinite(lp[bd]) else np.nan
        if not np.isfinite(ro[bd]) or ro[bd] <= 0:
            rec.update(status='skip', reason='buy_suspended')
            rows.append(rec)
            continue
        if np.isfinite(up_px) and ro[bd] >= up_px - LIMIT_TOL:
            rec.update(status='skip', reason='buy_limitup')
            rows.append(rec)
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
        rec['buy_date'] = dates[bd]
        rec['buy_qfq_open'] = float(co[bd])
        rec['buy_raw_open'] = float(ro[bd])
        if jj < 0:
            rec.update(status='pending', reason='sell_not_done',
                       hold_dates=dates[bd:n].copy(), hold_closes=cc[bd:n].copy())
        else:
            rec.update(status='settled', reason='ok',
                       sell_date=dates[jj], sell_qfq_open=float(co[jj]),
                       hold_dates=dates[bd:jj].copy(), hold_closes=cc[bd:jj].copy(),
                       gross=float(co[jj] / co[bd] - 1.0))
        rows.append(rec)
    return rows, cmp_stat


def generate_signals(workers=4, limit=None):
    inst = pd.read_parquet(os.path.join(DB, 'instruments.parquet'),
                           columns=['code', 'name', 'board'])
    inst = inst[inst['board'] != '北交所'].reset_index(drop=True)
    codes = inst['code'].tolist()
    if limit:
        codes = codes[:limit]
    name_map = dict(zip(inst['code'], inst['name']))
    t0 = time.time()
    allrows, agg = [], dict(cmp_weekly=0, cmp_precise=0, cmp_diff=0)
    with Pool(workers) as p:
        for k, (code, (rows, st)) in enumerate(zip(codes, p.imap(signal_one_stock, codes, chunksize=40))):
            for kk in agg:
                agg[kk] += st.get(kk, 0)
            allrows.extend(rows)
            if (k + 1) % 500 == 0:
                print(f'  信号进度 {k + 1}/{len(codes)}，累计 {len(allrows)} 条，{time.time() - t0:.0f}s', flush=True)
    for r in allrows:
        r['name'] = name_map.get(r['code'], '')
    print(f'信号生成完成：{len(allrows)} 条；精确买点 vs 周报脚本：'
          f'周报 {agg["cmp_weekly"]} / 精确 {agg["cmp_precise"]} / 差 {agg["cmp_diff"]}；'
          f'用时 {time.time() - t0:.0f}s', flush=True)
    return allrows, agg, name_map


def load_calendar():
    cal = pd.read_parquet(f'{DB}/inputs/trading_calendar.parquet')['trade_date']
    cal = pd.to_datetime(cal)
    cal = cal[(cal >= START) & (cal <= END)].sort_values().values.astype('datetime64[ns]')
    return cal


def pick_signals(cands, method, rng=None):
    if len(cands) <= 2:
        return list(cands)
    if method == 'A':
        return sorted(cands, key=lambda r: (-r['brick'], r['code']))[:2]
    if method == 'B':
        return sorted(cands, key=lambda r: (-r['gain'], r['code']))[:2]
    idx = rng.choice(len(cands), size=2, replace=False)
    return [cands[i] for i in sorted(idx)]


def close_on_or_before(p, d):
    j = np.searchsorted(p['hold_dates'], d, side='right') - 1
    if j < 0:
        j = 0
    return float(p['hold_closes'][j])


def simulate(signals_by_date, cal, grid, method, seed=None):
    """按固定 3 日批次网格跑组合净值。返回 (nav_df, trades, stats)。"""
    rng = np.random.default_rng(seed) if method == 'C' else None
    buys_by_date = defaultdict(list)
    skipped = defaultdict(int)
    for d in grid:
        cands = signals_by_date.get(d, [])
        if not cands:
            continue
        for s in pick_signals(cands, method, rng):
            if s['status'] == 'settled' or (s['status'] == 'pending' and s['reason'] == 'sell_not_done'):
                buys_by_date[s['buy_date']].append(s)
            else:
                skipped[s['reason'] or s['status']] += 1

    cash = INIT_CAP
    positions = []
    navs, hold_cnt = [], []
    trades = []

    for d in cal:
        # 1) 开盘先卖（到期或顺延后到期）
        keep = []
        for p in positions:
            sd = p['sell_date']
            if sd is not None and sd == d:
                gross = p['sell_qfq_open'] / p['buy_qfq_open'] - 1.0
                net = gross - COST
                cash += p['invest'] * (1.0 + net)
                trades.append(dict(
                    method=method, code=p['code'], name=p['name'],
                    signal_date=p['signal_date'], buy_date=p['buy_date'],
                    sell_date=d, brick=p['brick'], gain=p['gain'],
                    buy_raw_open=p['buy_raw_open'], buy_qfq_open=p['buy_qfq_open'],
                    sell_qfq_open=p['sell_qfq_open'], qty=p['qty'],
                    invest=p['invest'], gross=gross, net=net,
                    profit=p['invest'] * net))
            else:
                keep.append(p)
        positions = keep

        # 2) 开盘买
        for s in buys_by_date.get(d, []):
            ro_ = s['buy_raw_open']
            bo_ = s['buy_qfq_open']
            if not np.isfinite(ro_) or ro_ <= 0 or not np.isfinite(bo_) or bo_ <= 0:
                skipped['bad_price'] += 1
                continue
            alloc = min(LOT_CAP, cash)
            qty = int(np.floor(alloc / ro_ / 100.0 + 1e-9)) * 100
            if qty < 100:
                skipped['qty_lt100_or_cash'] += 1
                continue
            invest = qty * ro_
            cash -= invest
            sd = s['sell_date'] if s['status'] == 'settled' else None
            positions.append(dict(
                code=s['code'], name=s['name'], signal_date=s['date'],
                buy_date=d, sell_date=sd, brick=s['brick'], gain=s['gain'],
                buy_raw_open=ro_, buy_qfq_open=bo_,
                sell_qfq_open=(s['sell_qfq_open'] if s['status'] == 'settled' else np.nan),
                qty=qty, invest=invest, hold_dates=s['hold_dates'],
                hold_closes=s['hold_closes']))

        # 3) 收盘估值
        val = cash
        for p in positions:
            val += p['invest'] * close_on_or_before(p, d) / p['buy_qfq_open']
        navs.append(val)
        hold_cnt.append(len(positions))

    nav_df = pd.DataFrame(dict(date=cal, nav=np.array(navs), holdings=np.array(hold_cnt)))
    stats = dict(skipped=dict(skipped), pending_end=len(positions),
                 cash_end=cash, n_trades=len(trades))
    return nav_df, trades, stats


def max_dd_and_duration(navs):
    navs = np.asarray(navs, dtype=float)
    peak = np.maximum.accumulate(navs)
    dd = navs / peak - 1.0
    maxdd = float(dd.min()) if len(dd) else 0.0
    peak_i = 0
    maxdur = 0
    for i in range(1, len(navs)):
        if navs[i] >= navs[peak_i]:
            maxdur = max(maxdur, i - peak_i)
            peak_i = i
    maxdur = max(maxdur, len(navs) - 1 - peak_i)
    return maxdd, int(maxdur)


def yearly_returns(nav_df):
    d = nav_df.copy()
    d['year'] = pd.to_datetime(d['date']).dt.year
    out = {}
    prev = INIT_CAP
    for y, g in d.groupby('year'):
        end_nav = float(g['nav'].iloc[-1])
        out[int(y)] = end_nav / prev - 1.0
        prev = end_nav
    return out


def summarize_run(nav_df, trades, start_nav=INIT_CAP):
    navs = nav_df['nav'].values.astype(float)
    dates = pd.to_datetime(nav_df['date'])
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    cagr = (navs[-1] / start_nav) ** (1.0 / years) - 1.0 if navs[-1] > 0 else -1.0
    maxdd, maxdur = max_dd_and_duration(navs)
    nets = np.array([t['net'] for t in trades], dtype=float)
    return dict(
        end_nav=float(navs[-1]),
        total_ret=float(navs[-1] / start_nav - 1.0),
        cagr=float(cagr),
        maxdd=maxdd,
        maxdd_days=int(maxdur),
        n_trades=int(len(trades)),
        win_rate=float((nets > 0).mean()) if len(nets) else None,
        avg_net=float(nets.mean()) if len(nets) else None,
        avg_holdings=float(nav_df['holdings'].mean()),
        n_days=int(len(nav_df)),
    )


def build_svg(nav_a, nav_b, nav_c, dates, path):
    """三条净值曲线画一张 SVG（深色主题，无 emoji，矢量）。"""
    W, H = 1120, 500
    L, R, T, B = 76, 130, 96, 56
    pw, ph = W - L - R, H - T - B
    n = len(dates)
    allv = np.concatenate([nav_a, nav_b, nav_c])
    ymin = max(0.0, float(np.floor(allv.min() * 10) / 10 - 0.1))
    ymax = float(np.ceil(allv.max() * 10) / 10 + 0.1)
    if ymax <= ymin:
        ymax = ymin + 1.0

    def X(i):
        return L + (pw * i / max(n - 1, 1))

    def Y(v):
        return T + ph * (1 - (v - ymin) / (ymax - ymin))

    def poly(vals):
        return ' '.join(f'{X(i):.1f},{Y(v):.2f}' for i, v in enumerate(vals))

    years = pd.to_datetime(dates).year
    yt = []
    for y in range(int(years.min()), int(years.max()) + 1):
        idx = int(np.flatnonzero(years == y)[0])
        yt.append((y, X(idx)))

    span = ymax - ymin
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0):
        if span / step <= 8:
            break
    ticks = np.arange(np.ceil(ymin / step) * step, ymax + 1e-9, step)
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="-apple-system, \'PingFang SC\', \'Microsoft YaHei\', \'Noto Sans CJK SC\', sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#0f1419"/>',
        f'<text x="{L}" y="34" fill="#e6edf3" font-size="19" font-weight="600">'
        f'8848 考试版 K6a 组合级净值（4 万本金，一只 2 万，每 3 天一批，最多 2 只）</text>',
        f'<text x="{L}" y="58" fill="#8b949e" font-size="12.5">'
        f'成本 0.213%；2019-01-02 至 2026-12-25；数据 V1.3_20261225；C 为 20 次随机均值</text>',
    ]
    for v in ticks:
        y = Y(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L + pw}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        parts.append(f'<text x="{L - 8}" y="{y + 4:.1f}" fill="#8b949e" font-size="11" text-anchor="end">{v:.1f}</text>')
    parts.append(f'<text x="18" y="{T + ph / 2:.1f}" fill="#8b949e" font-size="12" text-anchor="middle" '
                 f'transform="rotate(-90 18 {T + ph / 2:.1f})">净值（起点 1.0 = 4 万元）</text>')
    if ymin < 1.0 < ymax:
        parts.append(f'<line x1="{L}" y1="{Y(1.0):.1f}" x2="{L + pw}" y2="{Y(1.0):.1f}" '
                     f'stroke="#6e7681" stroke-width="1" stroke-dasharray="5 4"/>')
    for y, x in yt:
        parts.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T + ph}" stroke="#161b22" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{T + ph + 20}" fill="#8b949e" font-size="11" text-anchor="middle">{y}</text>')
    parts.append(f'<polyline fill="none" stroke="#58a6ff" stroke-width="1.9" points="{poly(nav_a)}"/>')
    parts.append(f'<polyline fill="none" stroke="#f0883e" stroke-width="1.9" points="{poly(nav_b)}"/>')
    parts.append(f'<polyline fill="none" stroke="#3fb950" stroke-width="1.9" stroke-dasharray="5 3" points="{poly(nav_c)}"/>')
    ends = sorted([(nav_a[-1], '#58a6ff', 'A 砖柱'), (nav_b[-1], '#f0883e', 'B 涨幅'), (nav_c[-1], '#3fb950', 'C 随机')],
                  reverse=True)
    last_y = -1e9
    for v, col, lab in ends:
        yy = max(Y(v), last_y + 15)
        last_y = yy
        parts.append(f'<circle cx="{X(n - 1):.1f}" cy="{Y(v):.1f}" r="3" fill="{col}"/>')
        parts.append(f'<text x="{X(n - 1) + 8:.1f}" y="{yy + 4:.1f}" fill="{col}" font-size="11">{lab} {v:.2f}</text>')
    lx, ly = L + 14, T + 18
    parts.append(f'<rect x="{lx - 6}" y="{ly - 14}" width="336" height="26" rx="4" fill="#161b22" stroke="#30363d"/>')
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="#58a6ff" stroke-width="2"/>')
    parts.append(f'<text x="{lx + 28}" y="{ly + 4}" fill="#c9d1d9" font-size="11">A 砖柱值降序</text>')
    parts.append(f'<line x1="{lx + 126}" y1="{ly}" x2="{lx + 148}" y2="{ly}" stroke="#f0883e" stroke-width="2"/>')
    parts.append(f'<text x="{lx + 154}" y="{ly + 4}" fill="#c9d1d9" font-size="11">B 涨幅降序</text>')
    parts.append(f'<line x1="{lx + 242}" y1="{ly}" x2="{lx + 264}" y2="{ly}" stroke="#3fb950" stroke-width="2" stroke-dasharray="5 3"/>')
    parts.append(f'<text x="{lx + 270}" y="{ly + 4}" fill="#c9d1d9" font-size="11">C 随机20次均值</text>')
    parts.append('</svg>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--seeds', type=int, default=N_SEEDS)
    ap.add_argument('--outdir', default=ROOT)
    args = ap.parse_args()

    print(f'数据：{DB}')
    signals, cmp_stat, name_map = generate_signals(args.workers, args.limit)
    signals.sort(key=lambda r: (r['date'], r['code']))
    cal = load_calendar()
    print(f'交易日历：{cal[0]} ~ {cal[-1]}，{len(cal)} 个交易日')

    S = pd.DataFrame([{
        'code': r['code'], 'name': r['name'], 'date': r['date'],
        'brick': r['brick'], 'gain': r['gain'], 'raw_close_sig': r['raw_close_sig'],
        'status': r['status'], 'reason': r['reason'],
        'buy_date': r['buy_date'], 'buy_raw_open': r['buy_raw_open'],
        'sell_date': r['sell_date'],
        'gross': r['gross'],
        'net_0288': r['gross'] - OLD_COST if r['status'] == 'settled' else np.nan,
        'net_0213': r['gross'] - COST if r['status'] == 'settled' else np.nan,
    } for r in signals])

    settled = S[S['status'] == 'settled']
    print(f'信号总数 {len(S):,}；status: {S["status"].value_counts().to_dict()}；'
          f'reason: {S["reason"].value_counts().to_dict()}')
    print(f'已结算 {len(settled):,} 笔；gross 均值 {settled["gross"].mean()*100:+.4f}%；'
          f'0.288%口径 每笔净 {settled["net_0288"].mean()*100:+.4f}% 胜率 {(settled["net_0288"]>0).mean()*100:.2f}%；'
          f'0.213%口径 每笔净 {settled["net_0213"].mean()*100:+.4f}% 胜率 {(settled["net_0213"]>0).mean()*100:.2f}%')
    hist = settled[settled['date'] <= np.datetime64('2026-12-17')]
    print(f'历史窗口(信号日<=2026-12-17)：已结算 {len(hist):,} 笔，'
          f'0.288%口径 每笔净 {hist["net_0288"].mean()*100:+.4f}% 胜率 {(hist["net_0288"]>0).mean()*100:.2f}%')
    print(f'信号日原始收盘价 >200 的信号数：{int((S["raw_close_sig"] > 200).sum())}')

    # 检查按股票K线计数 vs 市场日历是否一致（停牌影响）
    full_cal = pd.read_parquet(f'{DB}/inputs/trading_calendar.parquet')['trade_date']
    full_cal = np.sort(pd.to_datetime(full_cal).values.astype('datetime64[ns]'))
    pos_cal = {d: i for i, d in enumerate(full_cal)}
    buy_mismatch = sell_mismatch = 0
    for r in signals:
        if r['status'] in ('settled', 'pending') and r['reason'] in ('ok', 'sell_not_done'):
            ci = pos_cal.get(r['date'])
            if ci is not None and ci + 1 < len(full_cal) and r['buy_date'] != full_cal[ci + 1]:
                buy_mismatch += 1
            if r['status'] == 'settled':
                if ci is not None and ci + 4 < len(full_cal) and r['sell_date'] != full_cal[ci + 4]:
                    sell_mismatch += 1
    print(f'按库内股票K线计数 vs 市场日历：买入日非市场次日 {buy_mismatch} 笔，卖出日非市场第4日 {sell_mismatch} 笔')

    sig_by_date = defaultdict(list)
    for r in signals:
        sig_by_date[r['date']].append(r)

    grid = cal[::3]
    print(f'批次网格：phase=0，共 {len(grid)} 个信号日（首 {grid[0]}，末 {grid[-1]}）')

    results, all_navs, all_trades, all_yearly, detail = {}, {}, [], {}, {}
    for method in ('A', 'B'):
        nav_df, trades, st = simulate(sig_by_date, cal, grid, method)
        summ = summarize_run(nav_df, trades)
        results[method] = summ
        all_navs[method] = nav_df
        all_trades.extend(trades)
        all_yearly[method] = yearly_returns(nav_df)
        detail[method] = st
        print(f'[{method}] 期末 {summ["end_nav"]:,.0f} 年化 {summ["cagr"]*100:+.2f}% '
              f'最大回撤 {summ["maxdd"]*100:.2f}% 最长回撤 {summ["maxdd_days"]} 日 '
              f'笔数 {summ["n_trades"]} 胜率 {summ["win_rate"]*100:.2f}% '
              f'均价净 {summ["avg_net"]*100:+.4f}% 平均持仓 {summ["avg_holdings"]:.2f} '
              f'跳过 {st["skipped"]} 期末未平 {st["pending_end"]}', flush=True)

    nav_mat, metrics_c, yearly_c, trades_c0 = [], [], [], None
    for sd in range(args.seeds):
        nav_df, trades, st = simulate(sig_by_date, cal, grid, 'C', seed=sd)
        nav_mat.append(nav_df['nav'].values)
        metrics_c.append(summarize_run(nav_df, trades))
        yearly_c.append(yearly_returns(nav_df))
        if sd == 0:
            trades_c0 = trades
            detail['C'] = st
    nav_c = np.mean(np.array(nav_mat), axis=0)
    summ_c = {k: float(np.mean([m[k] for m in metrics_c if m[k] is not None]))
              for k in metrics_c[0].keys()}
    yr_c = {y: float(np.mean([yy[y] for yy in yearly_c])) for y in yearly_c[0]}
    results['C'] = summ_c
    all_yearly['C'] = yr_c
    print(f'[C] 20次均值 期末 {summ_c["end_nav"]:,.0f} 年化 {summ_c["cagr"]*100:+.2f}% '
          f'最大回撤 {summ_c["maxdd"]*100:.2f}% 最长回撤 {summ_c["maxdd_days"]:.1f} 日 '
          f'笔数 {summ_c["n_trades"]:.1f} 胜率 {summ_c["win_rate"]*100:.2f}% '
          f'均价净 {summ_c["avg_net"]*100:+.4f}% 平均持仓 {summ_c["avg_holdings"]:.2f}', flush=True)

    # ---- 输出 ----
    outdir = args.outdir
    charts_dir = os.path.join(outdir, 'charts')
    charts_data = os.path.join(charts_dir, 'data')
    method_dir = os.path.join(outdir, 'method')
    os.makedirs(charts_data, exist_ok=True)
    os.makedirs(method_dir, exist_ok=True)

    nav_out = pd.DataFrame(dict(
        date=pd.to_datetime(cal).strftime('%Y-%m-%d'),
        A_nav=all_navs['A']['nav'].values.round(2),
        B_nav=all_navs['B']['nav'].values.round(2),
        C_nav=nav_c.round(2),
        A_holdings=all_navs['A']['holdings'].values,
        B_holdings=all_navs['B']['holdings'].values,
    ))
    nav_out.to_csv(os.path.join(charts_data, '组合级回测_净值_V1.0.csv'), index=False, encoding='utf-8-sig')

    yrs = sorted(all_yearly['A'].keys())
    yr_df = pd.DataFrame(dict(
        year=yrs,
        A=[all_yearly['A'][y] for y in yrs],
        B=[all_yearly['B'][y] for y in yrs],
        C=[all_yearly['C'][y] for y in yrs],
    ))
    yr_df.to_csv(os.path.join(method_dir, '组合级回测_逐年收益_V1.0.csv'), index=False, encoding='utf-8-sig')

    order = ['A', 'B', 'C']
    labels = {'A': 'A 砖柱值降序', 'B': 'B 当日涨幅降序', 'C': 'C 随机20次均值'}
    sum_rows = []
    for m in order:
        r = results[m]
        sum_rows.append(dict(
            方案=labels[m], 期末净值=round(r['end_nav'], 2),
            总收益=r['total_ret'], 年化=r['cagr'], 最大回撤=r['maxdd'],
            最长回撤天数=r['maxdd_days'], 交易笔数=r['n_trades'],
            胜率=r['win_rate'], 每笔净均值=r['avg_net'], 平均持仓只数=r['avg_holdings']))
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(os.path.join(method_dir, '组合级回测_汇总_V1.0.csv'), index=False, encoding='utf-8-sig')

    S['date'] = pd.to_datetime(S['date']).dt.strftime('%Y-%m-%d')
    S['buy_date'] = pd.to_datetime(S['buy_date']).dt.strftime('%Y-%m-%d')
    S['sell_date'] = pd.to_datetime(S['sell_date']).dt.strftime('%Y-%m-%d')
    S.to_csv(os.path.join(method_dir, '组合级回测_信号明细_V1.0.csv'), index=False, encoding='utf-8-sig')

    td = pd.DataFrame(all_trades)
    if trades_c0:
        tc = pd.DataFrame(trades_c0)
        tc['method'] = 'C_seed0'
        td = pd.concat([td, tc], ignore_index=True)
    for c in ('signal_date', 'buy_date', 'sell_date'):
        td[c] = pd.to_datetime(td[c]).dt.strftime('%Y-%m-%d')
    td.to_csv(os.path.join(method_dir, '组合级回测_交易明细_V1.0.csv'), index=False, encoding='utf-8-sig')

    svg_path = os.path.join(charts_dir, '组合级净值曲线_V1.0.svg')
    build_svg(all_navs['A']['nav'].values / INIT_CAP, all_navs['B']['nav'].values / INIT_CAP,
              nav_c / INIT_CAP, cal, svg_path)
    print('已输出：', svg_path)

    # 网格相位敏感性（每 3 天一批的起点有 3 种相位）
    sens = {}
    for ph in (0, 1, 2):
        g = cal[ph::3]
        sens[ph] = {}
        for m in ('A', 'B'):
            nav_df, trades, st = simulate(sig_by_date, cal, g, m)
            sens[ph][m] = summarize_run(nav_df, trades)
            sens[ph][m]['skipped'] = st['skipped']
        mets_c = []
        for sd in range(args.seeds):
            nav_df, trades, st = simulate(sig_by_date, cal, g, 'C', seed=sd)
            mets_c.append(summarize_run(nav_df, trades))
        sens[ph]['C'] = {k: float(np.mean([mm[k] for mm in mets_c if mm[k] is not None]))
                         for k in mets_c[0].keys()}
    print('相位敏感性：')
    for ph in (0, 1, 2):
        row = ' | '.join(f'{m}: 年化 {sens[ph][m]["cagr"]*100:+.2f}% DD {sens[ph][m]["maxdd"]*100:.1f}% '
                         f'期末 {sens[ph][m]["end_nav"]/10000:.2f}万' for m in ('A', 'B', 'C'))
        print(f'  phase{ph} ({len(cal[ph::3])}批): {row}')
    sens_rows = []
    for ph in (0, 1, 2):
        for m in ('A', 'B', 'C'):
            r = sens[ph][m]
            sens_rows.append(dict(
                相位=ph, 批次数=len(cal[ph::3]), 方案=labels[m],
                期末净值=round(r['end_nav'], 2), 年化=r['cagr'], 最大回撤=r['maxdd'],
                最长回撤天数=r['maxdd_days'], 交易笔数=r['n_trades'],
                胜率=r['win_rate'], 每笔净均值=r['avg_net'], 平均持仓只数=r['avg_holdings']))
    pd.DataFrame(sens_rows).to_csv(
        os.path.join(method_dir, '组合级回测_相位敏感性_V1.0.csv'),
        index=False, encoding='utf-8-sig')

    c_dist = {k: [m[k] for m in metrics_c] for k in ('cagr', 'maxdd', 'maxdd_days', 'n_trades', 'win_rate', 'end_nav')}
    meta = dict(
        data_db=DB, start=str(cal[0]), end=str(cal[-1]), n_days=len(cal),
        n_signals=len(S), status_counts=S['status'].value_counts().to_dict(),
        reason_counts=S['reason'].value_counts().to_dict(),
        settled=int(len(S[S['status'] == 'settled'])),
        settled_gross_mean=float(settled['gross'].mean()),
        settled_net_0288=float(settled['net_0288'].mean()),
        settled_win_0288=float((settled['net_0288'] > 0).mean()),
        settled_net_0213=float(settled['net_0213'].mean()),
        settled_win_0213=float((settled['net_0213'] > 0).mean()),
        hist_le_1217=int(len(hist)), hist_net_0288=float(hist['net_0288'].mean()),
        hist_win_0288=float((hist['net_0288'] > 0).mean()),
        cmp_precise_vs_weekly=cmp_stat,
        buy_mismatch=buy_mismatch, sell_mismatch=sell_mismatch,
        n_price_gt200_signals=int((S['raw_close_sig'] > 200).sum()),
        grid_days=int(len(grid)), grid_first=str(grid[0]), grid_last=str(grid[-1]),
        results=results, yearly=all_yearly,
        detail_skipped={k: detail[k]['skipped'] for k in detail},
        detail_pending={k: detail[k]['pending_end'] for k in detail},
        sensitivity=sens, c_dist=c_dist,
    )
    with open(os.path.join(method_dir, '组合级回测_汇总_V1.0.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print('完成。')


if __name__ == '__main__':
    main()
