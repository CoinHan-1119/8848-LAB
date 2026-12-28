# -*- coding: utf-8 -*-
"""8848 考试版 V1.0-K6a-V0a-Z1c-M0a-C1a 周报跑批脚本（可重复运行）

脚本版本：V1.0

冻结规则（一个字都不许改）：
  Z1c   : 绿转红后第 3 根红柱，且该根砖柱上穿 84
  K1    : 前 60 个交易日无涨停（库内 limit_up 字段）
  K2    : 信号日阳线（收盘 > 开盘）
  K3    : 实体 0 < (收-开)/开*100 <= 8
  K4    : 上影 <= 实体 1/4，(高-收)/开 <= 0.25*(收-开)/开
  K5    : 跳空 -1% ~ +1%，涨幅 3% ~ 8%
成交：T+1 开盘买、T+4 开盘卖，成本扣 0.288%。

用法：
  python3 tools/考试版周报.py                       # 跑全历史 + 本周
  python3 tools/考试版周报.py --week 2026-12-28     # 指定本周周一
  python3 tools/考试版周报.py --baseline-check      # 只核历史基准 3,933 笔

数据目录用环境变量 FS_DB 指定，缺省用仓库约定的共享盘路径。
输出：
  tools/out/考试版信号明细.csv   全部信号（含待结算）
  tools/out/考试版周报数据.json  本周清单 + 累计成绩 + 数据完整性
"""
import argparse
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from brick_lib import DB, brick_series

OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

STAMP_START = pd.Timestamp('2019-01-01')
STAMP_END = pd.Timestamp('2026-12-17')   # 历史基线窗口（数据包 current_end）
WARMUP = 250                             # 250 根预热，对应 3,933 笔
COST = 0.00288                           # 冻结成本：往返 0.288%
KPOS = 3
CROSS = 84.0
HOLD = 3                                 # T+1 买、T+4 卖 = 持 3 个交易日
SELL_POSTPONE = 10                       # 卖不出最多顺延 10 个交易日
LIMIT_TOL = 0.005


def load_codes():
    inst = pd.read_parquet(os.path.join(DB, 'instruments.parquet'),
                           columns=['code', 'name', 'board', 'is_delisted'])
    inst = inst[inst['board'] != '北交所'].reset_index(drop=True)
    return inst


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
    cross = np.isfinite(b) & np.isfinite(prev) & (b >= CROSS) & (prev < CROSS)

    cand = np.flatnonzero(cross & (kpos == KPOS) & (ix >= max(WARMUP, 60)))
    if cand.size == 0:
        return None

    # 库内涨停前 60 日无涨停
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

    # 严格按历史基线脚本的双精度比较（不加容差），保证与 3,933 笔口径可比
    keep = ((lu60 == 0)
            & (c > o)
            & (body_pct > 0) & (body_pct <= 8.0)
            & (upper <= 0.25 * body)
            & (gap >= -0.01) & (gap <= 0.01)
            & (gain >= 0.03) & (gain <= 0.08))
    sig = cand[keep]
    if sig.size == 0:
        return None

    rows = []
    for i in sig:
        bd = i + 1
        if bd >= n:
            rows.append(dict(date=dates[i], status='pending', reason='no_next_bar'))
            continue
        # 买入：开盘涨停或停牌不买
        up_px = np.round(rpc[bd] * (1 + lp[bd]), 2) if np.isfinite(lp[bd]) else np.nan
        if not np.isfinite(ro[bd]) or ro[bd] <= 0:
            rows.append(dict(date=dates[i], status='skip', reason='buy_suspended'))
            continue
        if np.isfinite(up_px) and ro[bd] >= up_px - LIMIT_TOL:
            rows.append(dict(date=dates[i], status='skip', reason='buy_limitup'))
            continue
        # 卖出：T+4 开盘，跌停/停牌顺延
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
            rows.append(dict(date=dates[i], buy_date=dates[bd], buy_px=co[bd],
                             buy_px_raw=ro[bd], status='pending', reason='sell_not_done'))
            continue
        bp = co[bd]
        sp = co[jj]
        gross = sp / bp - 1.0
        rows.append(dict(date=dates[i], buy_date=dates[bd], sell_date=dates[jj],
                         buy_px=bp, sell_px=sp,
                         buy_px_raw=ro[bd], sell_px_raw=ro[jj],
                         gross=gross,
                         net=gross - COST, status='settled', reason='ok'))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df['code'] = code
    return df


def max_consecutive_losses(net):
    best = cur = 0
    for x in net:
        if x < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize(V, end_date):
    S = V[V['status'] == 'settled'].copy()
    S = S[S['date'] <= np.datetime64(end_date)]
    # 最大连续亏损按卖出完成先后（sell_date, code）排序统计；净收益=0 视为中断
    S = S.sort_values(['sell_date', 'code']).reset_index(drop=True)
    net = S['net'].values
    pend = V[(V['status'] == 'pending') & (V['date'] <= np.datetime64(end_date))]
    return dict(
        笔数=int(len(S)),
        胜率=float((net > 0).mean()) if len(S) else None,
        每笔净收益=float(net.mean()) if len(S) else None,
        毛收益=float(S['gross'].mean()) if len(S) else None,
        最大连续亏损=max_consecutive_losses(net),
        待结算=int(len(pend)),
    )


def week_bounds(day):
    monday = pd.Timestamp(day)
    monday = monday - timedelta(days=monday.weekday())
    return monday, monday + timedelta(days=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', default=None, help='本周周一，YYYY-MM-DD，默认取今天')
    ap.add_argument('--since', default=None, help='补跑区间起点 YYYY-MM-DD，默认不列')
    ap.add_argument('--expect-last', default=None,
                    help='数据应到的最新交易日，默认本周一前一个周五')
    ap.add_argument('--baseline-check', action='store_true')
    args = ap.parse_args()

    week_start, week_end = week_bounds(args.week or pd.Timestamp.today().strftime('%Y-%m-%d'))
    expect_last = (pd.Timestamp(args.expect_last) if args.expect_last
                   else week_start - pd.Timedelta(days=3))

    inst = load_codes()
    name_map = dict(zip(inst['code'], inst['name']))
    codes = inst['code'].tolist()
    print(f'数据：{DB}')
    print(f'股票池：{len(codes)} 只（剔北交所，含退市；不剔 ST，沿用基线口径）')
    print(f'预热 {WARMUP} 根；本周 {week_start.date()} ~ {week_end.date()}', flush=True)

    t0 = time.time()
    parts = []
    for k, code in enumerate(codes):
        df = one_stock(code)
        if df is not None:
            parts.append(df)
        if (k + 1) % 500 == 0:
            print(f'  进度 {k + 1}/{len(codes)}，信号 {sum(len(x) for x in parts):,} 条，'
                  f'{time.time() - t0:.0f} 秒', flush=True)
    V = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if V.empty:
        sys.exit('错误：没有产生任何信号，检查数据目录。')
    V['name'] = V['code'].map(name_map)
    V = V.sort_values(['date', 'code']).reset_index(drop=True)
    V.to_csv(os.path.join(OUT, '考试版信号明细.csv'), index=False, encoding='utf-8-sig')
    print(f'合计信号 {len(V):,} 条，用时 {time.time() - t0:.0f} 秒', flush=True)

    # 数据完整性
    cal = pd.read_parquet(f'{DB}/inputs/trading_calendar.parquet')['trade_date']
    cal = pd.to_datetime(cal)
    data_end = cal.max()
    week_days = cal[(cal >= week_start) & (cal <= week_end)]
    complete = (data_end >= expect_last)

    print(f'数据最后交易日：{data_end.date()}；本周日历内交易日：'
          f'{[str(x.date()) for x in week_days]}；应到 {expect_last.date()}', flush=True)

    # 本周信号（只取本周）
    W = V[(V['date'] >= np.datetime64(week_start)) & (V['date'] <= np.datetime64(week_end))]
    week_rows = []
    for _, r in W.iterrows():
        week_rows.append(dict(
            date=str(pd.Timestamp(r['date']).date()), code=r['code'], name=r['name'],
            buy_date=(str(pd.Timestamp(r['buy_date']).date())
                      if isinstance(r.get('buy_date'), pd.Timestamp) else ''),
            buy_px=(None if pd.isna(r.get('buy_px_raw', r.get('buy_px')))
                    else round(float(r.get('buy_px_raw', r['buy_px'])), 4)),
            status=r['status'], reason=r['reason']))

    # 补跑区间信号
    backfill_rows = []
    if args.since:
        since = pd.Timestamp(args.since)
        B = V[(V['date'] >= np.datetime64(since)) & (V['date'] <= np.datetime64(data_end))]
        for _, r in B.sort_values(['date', 'code']).iterrows():
            backfill_rows.append(dict(
                date=str(pd.Timestamp(r['date']).date()), code=r['code'], name=r['name'],
                buy_date=(str(pd.Timestamp(r['buy_date']).date())
                          if isinstance(r.get('buy_date'), pd.Timestamp) else ''),
                buy_px=(None if pd.isna(r.get('buy_px_raw', r.get('buy_px')))
                        else round(float(r.get('buy_px_raw', r['buy_px'])), 4)),
                sell_date=(str(pd.Timestamp(r['sell_date']).date())
                           if isinstance(r.get('sell_date'), pd.Timestamp) else ''),
                net=(None if pd.isna(r.get('net')) else round(float(r['net']) * 100, 4)),
                status=r['status'], reason=r['reason']))

    # 累计成绩（截至本周，只算已结算；历史窗口从 2019-01-01 起）
    H = V[V['date'] >= np.datetime64(STAMP_START)].copy()
    cum = summarize(H, week_end)
    hist = summarize(H, STAMP_END)
    print('累计：', cum)
    print('历史基线窗口：', hist)

    result = dict(
        generated_at=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        week_start=str(week_start.date()), week_end=str(week_end.date()),
        data_end=str(data_end.date()), expect_last=str(expect_last.date()),
        data_complete=bool(complete),
        week_trading_days=[str(x.date()) for x in week_days],
        week_signals=week_rows,
        backfill_start=(str(pd.Timestamp(args.since).date()) if args.since else None),
        backfill_signals=backfill_rows,
        cumulative=cum,
        baseline_window=hist,
        pending=[dict(code=r['code'], name=r['name'],
                      date=str(pd.Timestamp(r['date']).date()),
                      buy_date=(str(pd.Timestamp(r['buy_date']).date())
                                if isinstance(r.get('buy_date'), pd.Timestamp) else None),
                      buy_px=(None if pd.isna(r.get('buy_px_raw', np.nan))
                              else round(float(r['buy_px_raw']), 4)))
                 for _, r in H[(H['status'] == 'pending')
                               & (H['date'] <= np.datetime64(week_end))].iterrows()],
        official_baseline=dict(笔数=3933, 胜率=0.4831, 每笔净收益=0.012106),
        params=dict(warmup=WARMUP, cost=COST, kpos=KPOS, cross=CROSS, hold=HOLD),
    )
    result['reconcile_3933'] = dict(
        已结算=hist['笔数'], 待结算=hist['待结算'],
        可成交合计=int(hist['笔数'] + hist['待结算']),
        差=3933 - int(hist['笔数'] + hist['待结算']),
    )
    with open(os.path.join(OUT, '考试版周报数据.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f'\n本周信号 {len(week_rows)} 条；补跑 {len(backfill_rows)} 条；累计 {cum["笔数"]:,} 笔，'
          f'胜率 {cum["胜率"] * 100:.2f}%，每笔净 {cum["每笔净收益"] * 100:+.4f}%，'
          f'最大连续亏损 {cum["最大连续亏损"]} 笔，待结算 {cum["待结算"]}')
    print('JSON：' + os.path.join(OUT, '考试版周报数据.json'))
    if args.baseline_check:
        fillable = hist['笔数'] + hist['待结算']
        ok = (fillable == 3933)
        print(f'基线核对：已结算 {hist["笔数"]:,} + 待结算 {hist["待结算"]} = {fillable:,} 笔 → '
              f'{"与 3,933 笔可成交基线一致" if ok else "与 3,933 笔不一致"}')


if __name__ == '__main__':
    main()
