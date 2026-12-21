# -*- coding: utf-8 -*-
"""组合级回测：最多同时持 2 只、每只 50% 资金、持 3 个交易日
信号 = Z1c + 前 60 日无涨停（Z1cK1f）；T+1 开盘买，第 3 个交易日开盘卖，成本 0.288%
挑法：fifo 先到先买 / cap 流通市值最小优先 / random 随机 10 次取中位
另出「不限仓位」基准（当日信号全额等权，隐含 3 日重叠叠加）
输出 portfolio.csv 与 charts/portfolio_pick.svg
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brick_lib import DB, load_calendar                       # noqa: E402
from run_baseline_ablation import one_stock, COST, BOARD_THR   # noqa: E402

SLOTS = 2
W = 1.0 / SLOTS
SEED = 20261221


def collect(cal):
    ins = pd.read_parquet(f'{DB}/instruments.parquet')
    ins = ins[ins['board'].isin(BOARD_THR)]
    from multiprocessing import Pool
    recs = []
    with Pool(5) as p:
        for code, res in zip(ins.code, p.starmap(
                one_stock, [(c, b, cal) for c, b in zip(ins.code, ins.board)], chunksize=20)):
            if res is None:
                continue
            mask, out = res['Z1cK1f']
            sel = mask & out['v3']
            if not sel.any():
                continue
            dates = res['dates']
            b = out['buy_idx'][sel]
            s = out['sell_idx3'][sel]
            recs.append(pd.DataFrame({
                'code': code, 'T': dates[sel], 'buy': dates[b], 'sell': dates[s],
                'ret': out[3][sel].astype(float) - COST, 'cap': out['cap'][sel],
            }))
    df = pd.concat(recs, ignore_index=True)
    df = df[df['ret'] == df['ret']]                       # 去 NaN
    df['T'] = pd.to_datetime(df['T'])
    df['buy'] = pd.to_datetime(df['buy'])
    df['sell'] = pd.to_datetime(df['sell'])
    return df.sort_values(['T', 'code']).reset_index(drop=True)


def simulate(df, cal, how='fifo', rng=None):
    """按天撮合；返回 (成交明细, 每日净值)"""
    by_day = {d: g for d, g in df.groupby('T')}
    days = [d for d in cal if d in by_day]          # 有信号的交易日，按时间顺序
    free_at = [None] * SLOTS                        # 每个仓位下一次空出的日期
    trades = []
    for d in days:
        cand = by_day[d]
        if how == 'cap':
            cand = cand.sort_values(['cap', 'code'], na_position='last')
        elif how == 'random':
            cand = cand.sample(frac=1.0, random_state=rng)
        for _, r in cand.iterrows():
            slot = next((i for i in range(SLOTS) if free_at[i] is None or free_at[i] <= r['buy']), None)
            if slot is None:
                continue
            free_at[slot] = r['sell']
            trades.append((r['T'], r['buy'], r['sell'], r['ret']))
    tr = pd.DataFrame(trades, columns=['T', 'buy', 'sell', 'ret'])
    daily = tr.assign(pnl=tr['ret'] / 100 * W).groupby('sell')['pnl'].sum()
    eq = (1 + daily).cumprod()
    return tr, eq


def metrics(tr, eq, cal, pos):
    if len(tr) == 0:
        return dict(n_trades=0, annual_return=0, max_drawdown=0, win_rate=0, avg_hold_days=0)
    full = eq.reindex(pd.to_datetime(cal)).ffill()
    full = full.loc[(full.index >= tr['buy'].min()) & (full.index <= tr['sell'].max())].fillna(1.0)
    peak = full.cummax()
    mdd = float((full / peak - 1).min())
    yrs = len(full) / 252
    ann = float(full.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else 0.0
    hold = np.array([pos[s] - pos[b] for b, s in zip(tr['buy'], tr['sell'])], dtype=float)
    return dict(n_trades=len(tr), annual_return=round(100 * ann, 2),
                max_drawdown=round(100 * mdd, 2),
                win_rate=round(100 * (tr['ret'] > 0).mean(), 2),
                avg_hold_days=round(float(hold.mean()), 2))


def unconstrained(df, cal):
    """不限仓位：当日信号等权满仓（3 日重叠=隐含叠加），按卖出日结算"""
    daily = df.assign(pnl=df.groupby('T')['ret'].transform(lambda s: s / len(s)) / 100) \
              .groupby('sell')['pnl'].sum().sort_index()
    eq = (1 + daily).cumprod()
    return df, eq


def svg(df, path):
    Wd, H = 720, 360
    pl, pr, pt, pb = 60, 24, 46, 72
    pw, ph = Wd - pl - pr, H - pt - pb
    v = df['annual_return'].values
    vmin, vmax = min(0.0, v.min()), max(0.0, v.max())
    rng = (vmax - vmin) or 1
    sc = lambda x: pt + ph - (x - vmin) / rng * ph
    gw = pw / len(df)
    bw = gw * 0.5
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wd}" height="{H}" viewBox="0 0 {Wd} {H}" '
           f'font-family="PingFang SC, Microsoft YaHei, sans-serif">',
           f'<rect width="{Wd}" height="{H}" fill="#ffffff"/>',
           f'<text x="{pl}" y="24" font-size="15" fill="#111">年化收益 · 最多同时持 2 只 / 持 3 日</text>']
    for t in (vmin, vmax):
        y = sc(t)
        out.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#eef1f4" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pl-8}" y="{y+4:.1f}" font-size="11" fill="#57606a" text-anchor="end">{t:.1f}%</text>')
    out.append(f'<line x1="{pl}" y1="{sc(0):.1f}" x2="{pl+pw}" y2="{sc(0):.1f}" stroke="#c9d1d9"/>')
    for i, r in enumerate(df.itertuples()):
        cx = pl + gw * (i + 0.5)
        y0, y1 = sc(0), sc(r.annual_return)
        top, hh = min(y0, y1), abs(y1 - y0)
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="#1f6feb" rx="2"/>')
        out.append(f'<text x="{cx:.1f}" y="{top-6:.1f}" font-size="11" fill="#24292f" text-anchor="middle">{r.annual_return:+.1f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{H-pb+22:.1f}" font-size="11" fill="#24292f" text-anchor="middle">{r.method}</text>')
        out.append(f'<text x="{cx:.1f}" y="{H-pb+40:.1f}" font-size="10" fill="#57606a" text-anchor="middle">回撤 {r.max_drawdown:.1f}%</text>')
    out.append('</svg>')
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


def main():
    cal = pd.to_datetime(load_calendar())
    pos = {d: i for i, d in enumerate(cal)}
    df = collect(cal)
    print('信号笔数', len(df), '交易日', df['T'].nunique())
    df.to_parquet('/tmp/sig_z1ck1f.parquet')
    first2 = df.groupby('T').head(2)['ret']
    print('诊断: 全样本均值 %.4f%% | 每日前2笔(按代码) %.4f%% | 每日前2笔胜率 %.2f%%'
          % (df['ret'].mean(), first2.mean(), 100 * (first2 > 0).mean()))
    rows = []
    for how, name in (('fifo', '先到先买'), ('cap', '流通市值最小'), ('random', '随机10次中位')):
        if how == 'random':
            runs = [simulate(df, cal, 'random', rng=SEED + i) for i in range(10)]
            ms = pd.DataFrame([metrics(t, e, cal, pos) for t, e in runs])
            agg = ms.median().to_dict()
            agg['n_trades'] = int(agg['n_trades'])
        else:
            tr, eq = simulate(df, cal, how)
            agg = metrics(tr, eq, cal, pos)
            if how == 'fifo':
                print('持仓诊断: 均值 %.4f%% 最小 %.2f%% p1 %.2f p5 %.2f <-20%%的笔数 %d 期末净值 %.3f'
                      % (tr['ret'].mean(), tr['ret'].min(), tr['ret'].quantile(.01),
                         tr['ret'].quantile(.05), int((tr['ret'] < -20).sum()), eq.iloc[-1]))
                print('最差5天:', ((tr.assign(p=tr['ret'] * W).groupby('sell')['p'].sum()) / 100)
                      .nsmallest(5).round(4).to_dict())
        agg['method'] = name
        rows.append(agg)
    dfu, equ = unconstrained(df, cal)
    mu = metrics(dfu, equ, cal, pos)
    mu['method'] = '不限仓位(基准)'
    rows.append(mu)
    res = pd.DataFrame(rows)[['method', 'n_trades', 'annual_return', 'max_drawdown',
                              'win_rate', 'avg_hold_days']]
    print(res.to_string(index=False))
    res.to_csv('portfolio.csv', index=False, encoding='utf-8')
    os.makedirs('../charts', exist_ok=True)
    svg(res[res.method != '不限仓位(基准)'], '../charts/portfolio_pick.svg')
    print('svg 写出')


if __name__ == '__main__':
    main()
