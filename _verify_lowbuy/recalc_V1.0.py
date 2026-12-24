# 独立复算：低吸斩妖（不引用任何他人脚本/结果）
# 用法: python3 recalc.py [--sell-rule flag|openlock] [--buy-rule yizi|openlock] [--cost 0.00213] [--tag name]
import os, sys, time, json, argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool

D = '/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.3/A股回测数据库_V1.2'
SIG_START = pd.Timestamp('2019-01-01')
SIG_END = pd.Timestamp('2026-12-17')
HOLDS = [1, 3, 5]
CFG = {}

def get_cal():
    cal = pd.read_parquet(f'{D}/inputs/trading_calendar.parquet')['trade_date']
    return pd.DatetimeIndex(pd.to_datetime(cal)).values.astype('datetime64[ns]')

def universe(include_bj=False):
    inst = pd.read_parquet(f'{D}/instruments.parquet', columns=['code', 'board', 'is_delisted', 'name'])
    if not include_bj:
        inst = inst[inst['board'] != '北交所']
    return inst['code'].tolist(), inst

def analyze_one(code):
    """返回 (trades per hold, bench_sum per hold, bench_cnt per hold)"""
    q = pd.read_parquet(f'{D}/daily_qfq/{code}.parquet',
                        columns=['date', 'qfq_open', 'qfq_high', 'qfq_low', 'qfq_close'])
    r = pd.read_parquet(f'{D}/daily_raw/{code}.parquet',
                        columns=['date', 'open', 'high', 'low', 'is_suspended', 'tradable',
                                 'limit_up', 'limit_down', 'is_st'])
    m = q.merge(r, on='date', how='inner', validate='one_to_one')
    if len(m) < 30:
        return None
    m = m.sort_values('date')
    dates = pd.DatetimeIndex(m['date'])
    c = m['qfq_close'].to_numpy(float)
    h = m['qfq_high'].to_numpy(float)
    lo = m['qfq_low'].to_numpy(float)
    op = m['qfq_open'].to_numpy(float)
    rop = m['open'].to_numpy(float)
    rh = m['high'].to_numpy(float)
    rl = m['low'].to_numpy(float)
    susp = m['is_suspended'].to_numpy(bool)
    trad = m['tradable'].to_numpy(bool)
    lu = m['limit_up'].to_numpy(bool)
    ld = m['limit_down'].to_numpy(bool)
    st = m['is_st'].to_numpy(bool)
    n = len(m)

    sc = pd.Series(c)
    W = CFG.get('c2_window', 3)
    if CFG.get('ind_drop'):
        # 只在「有真实成交价」的行上算指标（停牌补行不参与），与通达信等软件的K线序列一致
        okr = np.isfinite(c)
        oki = np.where(okr)[0]
        cs, hs, ls = c[oki], h[oki], lo[oki]
        ma_s = pd.Series(cs).rolling(20, min_periods=20).mean().to_numpy()
        hh_s = pd.Series(hs).rolling(10, min_periods=10).max().to_numpy()
        ll_s = pd.Series(ls).rolling(10, min_periods=10).min().to_numpy()
        pre_s = np.concatenate(([np.nan], cs[:-1]))
        dn_s = cs < pre_s
        c2_s = dn_s.copy()
        for k in range(1, W):
            c2_s |= np.concatenate((np.zeros(k, bool), dn_s[:-k]))
        ma20 = np.full(n, np.nan); hhv = np.full(n, np.nan); llv = np.full(n, np.nan)
        prev = np.full(n, np.nan); c2 = np.zeros(n, bool)
        ma20[oki] = ma_s; hhv[oki] = hh_s; llv[oki] = ll_s; prev[oki] = pre_s; c2[oki] = c2_s
    else:
        ma20 = sc.rolling(20, min_periods=20).mean().to_numpy()
        hhv = pd.Series(h).rolling(10, min_periods=10).max().to_numpy()
        llv = pd.Series(lo).rolling(10, min_periods=10).min().to_numpy()
        prev = sc.shift(1).to_numpy()
        dn = c < prev
        c2 = dn.copy()
        for k in range(1, W):
            c2 |= np.concatenate((np.zeros(k, bool), dn[:-k]))

    with np.errstate(invalid='ignore', divide='ignore'):
        wr = 100.0 * (hhv - c) / (hhv - llv)
        c1 = lo < ma20 * 1.03
        c3 = wr >= 80 if CFG.get('wr_ge') else wr > 80
        c4 = (c > op) & (c / prev > 1.03)
    sig = c1 & c2 & c3 & c4
    sig &= ~np.isnan(ma20) & ~np.isnan(wr) & ~np.isnan(prev) & ~np.isnan(c) & ~np.isnan(op) & ~np.isnan(lo)

    inrange = (dates >= SIG_START) & (dates <= SIG_END)
    sig &= inrange

    # 买：T+1 开盘
    if CFG['buy_rule'] == 'yizi':
        yizi = lu & np.isfinite(rh) & np.isfinite(rl) & (rh == rl)
    else:  # openlock: 开盘即在涨停价
        yizi = lu & np.isfinite(rop) & np.isfinite(rh) & (rop >= rh - 1e-9)
    if CFG['buy_rule'] == 'noyizi':
        blk_buy = susp | (~trad)
    elif CFG['buy_rule'] == 'none':
        blk_buy = np.zeros(n, bool)
    else:
        blk_buy = susp | (~trad) | yizi
    buyable = ~blk_buy

    # 卖：到期跌停/停牌顺延
    if CFG['sell_rule'] == 'flag':
        blk_sell = susp | (~trad) | ld
    else:
        blk_sell = susp | (~trad) | (ld & (np.nan_to_num(rop) <= np.nan_to_num(rl) + 1e-9))
    sellable = ~blk_sell
    sellable &= np.isfinite(op)

    # 下一个可卖位置
    s_idx = np.where(sellable)[0]
    if len(s_idx) > 0:
        pos = np.searchsorted(s_idx, np.arange(n))
        posc = np.minimum(pos, len(s_idx) - 1)
        nsell = np.where(pos < len(s_idx), s_idx[posc], -1)
    else:
        nsell = np.full(n, -1)

    out_trades = {}
    out_sum = {}
    out_cnt = {}
    cal_idx = np.searchsorted(CFG['cal'], dates.values)
    for H in HOLDS:
        tgt = np.arange(n) + 1 + H
        exit_i = np.full(n, -1)
        ok = tgt < n
        exit_i[ok] = nsell[tgt[ok]]
        if CFG.get('bench_nosell'):
            eb = np.full(n, -1)
            ii = np.where(tgt < n)[0]
            tt = tgt[ii]
            fin = np.isfinite(op[tt])
            eb[ii[fin]] = tt[fin]
            exit_i_bench = eb
        else:
            exit_i_bench = exit_i

        buy_i = np.arange(n) + 1
        can = np.zeros(n, bool)
        vi = np.where(buy_i < n)[0]
        can[vi] = buyable[buy_i[vi]] & np.isfinite(op[buy_i[vi]])
        good = can & (exit_i > buy_i) & np.isfinite(op[np.clip(exit_i, 0, n - 1)])
        entry = np.where(good, op[np.clip(buy_i, 0, n - 1)], np.nan)
        ex_p = np.where(good, op[np.clip(exit_i, 0, n - 1)], np.nan)
        gross = ex_p / entry - 1.0
        net = gross - CFG['cost']

        # 基准：所有可成交股票，同一套买卖
        good_b = can & (exit_i_bench > buy_i) & np.isfinite(op[np.clip(exit_i_bench, 0, n - 1)])
        bench_ok = good_b & inrange
        if CFG.get('bench_nost'):
            bench_ok &= ~st
        if CFG.get('bench_new', 0):
            age = np.cumsum(np.isfinite(c))
            bench_ok &= age >= CFG['bench_new']
        cal_idx = np.searchsorted(CFG['cal'], dates.values)
        entry_b = op[np.clip(buy_i, 0, n - 1)]
        ex_p_b = op[np.clip(exit_i_bench, 0, n - 1)]
        net_b = np.where(bench_ok, ex_p_b / entry_b - 1.0 - CFG['cost'], np.nan)
        bs = np.bincount(cal_idx[bench_ok], weights=net_b[bench_ok], minlength=len(CFG['cal']))
        bc = np.bincount(cal_idx[bench_ok], minlength=len(CFG['cal']))

        sig_ok = sig & good
        out_trades[H] = (cal_idx[sig_ok], net[sig_ok], gross[sig_ok],
                         cal_idx[np.clip(buy_i, 0, n - 1)][sig_ok], cal_idx[np.clip(exit_i, 0, n - 1)][sig_ok])
        out_sum[H] = bs.astype(float)
        out_cnt[H] = bc.astype(np.int32)
    # 漏斗（以 H=1 口径统计）
    H = HOLDS[0]
    tgt = np.arange(n) + 1 + H
    exit_i = np.full(n, -1); ok = tgt < n; exit_i[ok] = nsell[tgt[ok]]
    buy_i = np.arange(n) + 1
    has_row = np.zeros(n, bool); vi = np.where(buy_i < n)[0]; has_row[vi] = True
    susp_b = np.zeros(n, bool); susp_b[vi] = susp[buy_i[vi]] | (~trad[buy_i[vi]])
    yizi_b = np.zeros(n, bool); yizi_b[vi] = yizi[buy_i[vi]]
    no_exit = np.zeros(n, bool); no_exit[vi] = ~((exit_i[vi] > buy_i[vi]) & np.isfinite(op[np.clip(exit_i[vi], 0, n - 1)]))
    funnel = dict(sig=int(sig.sum()),
                  sig_no_buyrow=int((sig & ~has_row).sum()),
                  sig_buy_susp=int((sig & has_row & susp_b).sum()),
                  sig_buy_yizi=int((sig & has_row & yizi_b).sum()),
                  sig_no_exit=int((sig & has_row & ~susp_b & ~yizi_b & no_exit).sum()))
    return out_trades, out_sum, out_cnt, funnel

def chunk_worker(codes):
    ts = {H: [] for H in HOLDS}
    bs = {H: None for H in HOLDS}
    bc = {H: None for H in HOLDS}
    fn = {}
    for code in codes:
        try:
            res = analyze_one(code)
        except Exception as e:
            print('ERR', code, repr(e), file=sys.stderr)
            continue
        if res is None:
            continue
        tr, s, cn, f = res
        for H in HOLDS:
            if len(tr[H][0]):
                ts[H].append((np.full(len(tr[H][0]), code, dtype=object),) + tr[H])
            bs[H] = s[H] if bs[H] is None else bs[H] + s[H]
            bc[H] = cn[H] if bc[H] is None else bc[H] + cn[H]
        for k, v in f.items():
            fn[k] = fn.get(k, 0) + v
    return ts, bs, bc, fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sell-rule', default='flag', choices=['flag', 'openlock'])
    ap.add_argument('--buy-rule', default='yizi', choices=['yizi', 'openlock', 'noyizi', 'none'])
    ap.add_argument('--cost', type=float, default=0.00213)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--include-bj', action='store_true')
    ap.add_argument('--c2-window', type=int, default=3)
    ap.add_argument('--wr-ge', action='store_true')
    ap.add_argument('--ind-drop', action='store_true')
    ap.add_argument('--bench-new', type=int, default=0)
    ap.add_argument('--bench-nost', action='store_true')
    ap.add_argument('--bench-nosell', action='store_true')
    a = ap.parse_args()
    CFG['sell_rule'] = a.sell_rule
    CFG['buy_rule'] = a.buy_rule
    CFG['cost'] = a.cost
    CFG['c2_window'] = a.c2_window
    CFG['wr_ge'] = a.wr_ge
    CFG['ind_drop'] = a.ind_drop
    CFG['bench_new'] = a.bench_new
    CFG['bench_nost'] = a.bench_nost
    CFG['bench_nosell'] = a.bench_nosell
    CFG['cal'] = get_cal()

    codes, inst = universe(a.include_bj)
    chunks = [codes[i::a.workers * 12] for i in range(a.workers * 12)]
    chunks = [c for c in chunks if c]
    t0 = time.time()
    with Pool(a.workers) as p:
        results = p.map(chunk_worker, chunks, chunksize=1)
    print('elapsed', round(time.time() - t0, 1), 's', file=sys.stderr)

    cal = CFG['cal']
    ncal = len(cal)
    tr = {H: ([], [], [], [], [], []) for H in HOLDS}
    bsum = {H: np.zeros(ncal) for H in HOLDS}
    bcnt = {H: np.zeros(ncal, np.int64) for H in HOLDS}
    funnel = {}
    for ts, bs, bc, fn_part in results:
        for k, v in fn_part.items():
            funnel[k] = funnel.get(k, 0) + v
        for H in HOLDS:
            for arr in ts[H]:
                for i in range(6):
                    tr[H][i].append(arr[i])
            bsum[H] += bs[H]; bcnt[H] += bc[H]

    cal_dates = pd.DatetimeIndex(cal)
    res = {'cfg': {k: CFG[k] for k in ['sell_rule', 'buy_rule', 'cost']}, 'holds': {}}
    per_day_all = {}
    for H in HOLDS:
        codes_a = np.concatenate(tr[H][0]) if tr[H][0] else np.array([])
        sidx = np.concatenate(tr[H][1]) if tr[H][1] else np.array([])
        net = np.concatenate(tr[H][2]) if tr[H][2] else np.array([])
        gross = np.concatenate(tr[H][3]) if tr[H][3] else np.array([])
        bidx = np.concatenate(tr[H][4]) if tr[H][4] else np.array([])
        eidx = np.concatenate(tr[H][5]) if tr[H][5] else np.array([])
        sdates = cal_dates[sidx.astype(int)]
        years = sdates.year

        df = pd.DataFrame({'code': codes_a, 'sidx': sidx, 'net': net, 'gross': gross,
                           'buy_i': bidx, 'exit_i': eidx, 'year': years})
        g = df.groupby('sidx')['net'].agg(['mean', 'sum', 'count'])
        bench_mean = np.where(bcnt[H] > 0, bsum[H] / np.maximum(bcnt[H], 1), np.nan)
        g['bench'] = bench_mean[g.index.astype(int)]
        g['excess'] = g['mean'] - g['bench']
        g = g.dropna(subset=['bench'])

        mu = g['excess'].mean()
        sd = g['excess'].std(ddof=1)
        tstat = mu / (sd / np.sqrt(len(g))) if len(g) > 1 and sd > 0 else np.nan

        total = df['net'].sum()
        dsum = g['sum'].sort_values(ascending=False)
        top1 = dsum.iloc[0] / total if total != 0 else np.nan
        top5 = dsum.iloc[:5].sum() / total if total != 0 else np.nan

        yr = df.groupby('year').agg(n=('net', 'size'), win=('net', lambda x: (x > 0).mean()),
                                    mean_net=('net', 'mean'), sum_net=('net', 'sum'))
        yr['excess'] = g.groupby(g.index.astype(int).map(lambda i: cal_dates[i].year))['excess'].mean().values[:len(yr)] if False else np.nan
        # 年度日均超额
        gy = g.copy(); gy['year'] = cal_dates[gy.index.astype(int)].year
        yex = gy.groupby('year')['excess'].mean()

        res['holds'][H] = {
            'n': int(len(df)),
            'win_net': float((df['net'] > 0).mean()),
            'win_gross': float((df['gross'] > 0).mean()),
            'mean_net': float(df['net'].mean()),
            'median_net': float(df['net'].median()),
            'mean_gross': float(df['gross'].mean()),
            'days': int(len(g)),
            'daily_excess_mean': float(mu),
            'daily_excess_std': float(sd),
            't': float(tstat),
            'top1_share': float(top1),
            'top5_share': float(top5),
            'yearly': {int(y): {'n': int(r['n']), 'win': float(r['win']), 'mean_net': float(r['mean_net']),
                                'sum_net': float(r['sum_net']), 'daily_excess': float(yex.get(y, np.nan))}
                       for y, r in yr.iterrows()},
        }
        df.to_parquet(f'/workspace/8848-LAB-s2tqjdgv/_verify_lowbuy/trades_{a.tag}_H{H}.parquet')
        gd = g.copy()
        gd.index = cal_dates[gd.index.astype(int)]
        gd.to_csv(f'/workspace/8848-LAB-s2tqjdgv/_verify_lowbuy/out/daily_{a.tag}_H{H}.csv')
        per_day_all[H] = g

    os.makedirs('/workspace/8848-LAB-s2tqjdgv/_verify_lowbuy/out', exist_ok=True)
    with open(f'/workspace/8848-LAB-s2tqjdgv/_verify_lowbuy/out/result_{a.tag}.json', 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for H in HOLDS:
        r = res['holds'][H]
        print(f"H={H} n={r['n']} win={r['win_net']*100:.2f}% mean_net={r['mean_net']*100:.3f}% "
              f"gross={r['mean_gross']*100:.3f}% days={r['days']} exc={r['daily_excess_mean']*100:.3f}pp "
              f"t={r['t']:.2f} top1={r['top1_share']*100:.1f}% top5={r['top5_share']*100:.1f}%")
    for H in HOLDS:
        print('YEAR', H, json.dumps(res['holds'][H]['yearly'], ensure_ascii=False))
    print('FUNNEL', json.dumps(funnel, ensure_ascii=False))
    res['funnel'] = funnel
    with open(f'/workspace/8848-LAB-s2tqjdgv/_verify_lowbuy/out/result_{a.tag}.json', 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print('files', len(codes), 'universe')

if __name__ == '__main__':
    main()
