# -*- coding: utf-8 -*-
"""8848 裸信号 D0 一键跑：先 20 只小样本，再全库。

用法：
    python tools/跑8848.py --stocks 20
    python tools/跑8848.py --all

只依赖 pandas、numpy、pyarrow；数据目录用环境变量 FS_DB 指定。
"""
import argparse
import hashlib
import json
import os
import sys
import time
import unicodedata

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from brick_lib import brick_series

CF = 10000.0
STAMP_CUT = pd.Timestamp('2023-08-28')
IN = (pd.Timestamp('2019-01-01'), pd.Timestamp('2023-12-31'))
OU = (pd.Timestamp('2024-01-01'), pd.Timestamp('2099-01-01'))
OFFICIAL_CSV = os.path.join(ROOT, 'V1.0-K0V0Z0M0_20261220', '结果.csv')


def load_db():
    db = os.environ.get('FS_DB', '').strip()
    if not db:
        sys.exit('错误：没有设置 FS_DB。先执行：\n'
                 '  export FS_DB="$HOME/8848-LAB/data/A股回测数据库_V1.2"')
    need = ['instruments.parquet', 'daily_qfq', 'daily_raw', 'inputs/trading_calendar.parquet']
    miss = [x for x in need if not os.path.exists(os.path.join(db, x))]
    if miss:
        sys.exit('错误：FS_DB 指向的目录不对，缺少：' + '、'.join(miss) +
                 '\n当前 FS_DB=' + db)
    return db


def fingerprint(db, inst):
    meta = {}
    mp = os.path.join(db, 'meta.json')
    if os.path.isfile(mp):
        try:
            with open(mp, encoding='utf-8') as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    h = hashlib.sha256()
    for rel in ['instruments.parquet', 'meta.json', 'inputs/trading_calendar.parquet']:
        p = os.path.join(db, rel)
        if os.path.isfile(p):
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
    cnt = meta.get('counts', {})
    dr = meta.get('date_ranges', {})
    rows = cnt.get('rows_total')
    rows_s = f'{rows:,}' if isinstance(rows, int) else '?'
    name = meta.get('name') or os.path.basename(db.rstrip('/'))
    ver = meta.get('version', '?')
    return (f'{name}_{ver}｜{cnt.get("symbols_total", len(inst))} 只'
            f'（含退市 {cnt.get("symbols_delisted", "?")}）｜{rows_s} 行｜'
            f'{dr.get("overall_start", "?")}~{dr.get("overall_end", "?")}｜'
            f'关键文件 sha256 {h.hexdigest()[:12]}')


def extract(db, codes, kpos, cross):
    res = []
    skip = dict(no_fill=0, un_sold=0, base=0)
    t0 = time.time()
    total = len(codes)
    for nc, code in enumerate(codes):
        qfq = os.path.join(db, 'daily_qfq', f'{code}.parquet')
        raw = os.path.join(db, 'daily_raw', f'{code}.parquet')
        if not (os.path.isfile(qfq) and os.path.isfile(raw)):
            sys.exit(f'错误：缺少股票文件 {code}，数据包不完整：{qfq}')
        q = pd.read_parquet(qfq)
        r = pd.read_parquet(raw)
        if len(q) != len(r):
            continue
        ok = (r['tradable'].values.astype(bool)
              & q['qfq_close'].notna().values
              & q['qfq_high'].notna().values)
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
        with np.errstate(invalid='ignore'):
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
        kpos_arr = np.where(aa & (lastcc >= 0), ix - lastcc + 1, 0)
        xg = np.isfinite(b) & np.isfinite(prev) & (b >= cross) & (prev < cross)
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
        for i in np.flatnonzero(xg & np.isin(kpos_arr, kpos)):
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
            res.append(dict(
                code=code, date=dates[i], buy_date=dates[bd], kpos=int(kpos_arr[i]),
                bp=co[bd], sp=co[j], sd=dates[j],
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
            ))
        if total > 200 and (nc + 1) % 500 == 0:
            print(f'  进度 {nc + 1}/{total} 只，已出信号 {len(res):,} 条，'
                  f'已用 {time.time() - t0:.0f} 秒', flush=True)
    if not res:
        sys.exit('错误：这些股票没有产生任何信号。检查 FS_DB 是否指向 A股回测数据库_V1.2。')
    V = pd.DataFrame(res)
    stamp = np.where(pd.to_datetime(V['buy_date']) < STAMP_CUT, 0.001, 0.0005)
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
    V['buy_date'] = pd.to_datetime(V['buy_date'])
    V = V[V['buy_date'] >= pd.Timestamp('2019-01-01')].reset_index(drop=True)
    return V, skip, time.time() - t0


def build_table(V):
    cal = sorted(V['buy_date'].unique())

    def met(g, per=None):
        if per is not None:
            g = g[(g['buy_date'] >= per[0]) & (g['buy_date'] <= per[1])]
        r = g['net5'].values
        if len(r) < 30:
            return None
        w, ls = r[r > 0], r[r < 0]
        de = g.groupby('buy_date')['net5'].mean()
        eq = np.cumprod(1 + de.reindex(cal).fillna(0.0).values)
        return dict(笔数=len(r), 日数=int(g['buy_date'].nunique()), 每笔=r.mean(),
                    毛=g['gross'].mean(),
                    成本bp=(g['gross'].mean() - r.mean()) * 1e4,
                    胜率=(r > 0).mean(),
                    盈亏比=(w.mean() / abs(ls.mean())) if len(w) and len(ls) else np.nan,
                    日等权=de.mean(),
                    回撤=(eq / np.maximum.accumulate(eq) - 1).min())

    V = V.copy()
    V['gross'] = (V['sp'] * V['qty5'] - V['bp'] * V['qty5']) / (V['bp'] * V['qty5'])
    rows = []

    def add(dim, code, name, kind, g):
        s = met(g)
        if s is None:
            rows.append(dict(维度=dim, 编号=code, 档次=name, 类型=kind,
                             笔数=len(g), 买入日数=int(g['buy_date'].nunique()),
                             保留率=round(len(g) / len(V) * 100, 2) if len(V) else 0.0,
                             每笔净=np.nan, 毛收益=np.nan, 平均成本bp=np.nan, 胜率=np.nan,
                             盈亏比=np.nan, 日等权=np.nan, 最大回撤=np.nan,
                             样本内每笔=np.nan, 样本外每笔=np.nan, 过26bp=''))
            return
        inner = met(g, IN)
        outer = met(g, OU)
        rows.append(dict(
            维度=dim, 编号=code, 档次=name, 类型=kind,
            笔数=s['笔数'], 买入日数=s['日数'],
            保留率=round(s['笔数'] / len(V) * 100, 2) if len(V) else 0.0,
            每笔净=round(s['每笔'] * 100, 4),
            毛收益=round(s['毛'] * 100, 4),
            平均成本bp=round(s['成本bp'], 1),
            胜率=round(s['胜率'] * 100, 2),
            盈亏比=round(s['盈亏比'], 2),
            日等权=round(s['日等权'] * 100, 4),
            最大回撤=round(s['回撤'] * 100, 2),
            样本内每笔=round(inner['每笔'] * 100, 4) if inner else np.nan,
            样本外每笔=round(outer['每笔'] * 100, 4) if outer else np.nan,
            过26bp='是' if s['每笔'] > 0 else '否'))

    sing = [
        ('基准', 'D0', 'D0 裸信号', pd.Series(True, index=V.index)),
        ('K', 'K1', 'K1 阳线', V['k1'] == 1),
        ('K', 'K2', 'K2 上影≤实体/2', V['k2'] == 1),
        ('K', 'K3', 'K3 实体≥2%', V['k3'] == 1),
        ('K', 'K4', 'K4 前14日无涨停', V['k4'] == 1),
        ('K', 'K5', 'K5 当日涨幅≤5%且不涨停', V['k7'] == 1),
        ('M', 'M1', 'M1 收盘<MA60', V['f1'] == 1),
        ('M', 'M2', 'M2 白线低于黄线且5日收敛', V['k5'] == 1),
        ('M', 'M3', 'M3 白线下满20日', V['k6'] == 1),
    ]
    key = [
        ('K', 'K1 阳线', V['k1'] == 1),
        ('K', 'K2 +上影≤实体/2', V['k2'] == 1),
        ('K', 'K3 +实体≥2%', V['k3'] == 1),
        ('K', 'K4 +前14日无涨停', V['k4'] == 1),
        ('M', 'M2 +白线低于黄线且5日收敛', V['k5'] == 1),
        ('M', 'M3 +白线下满20日', V['k6'] == 1),
        ('K', 'K5 +涨幅≤5%且不涨停', V['k7'] == 1),
        ('M', 'M1 +收盘<MA60', V['f1'] == 1),
    ]
    for dim, code, name, mask in sing:
        add(dim, code, name, '单独加', V[mask])
    m = pd.Series(True, index=V.index)
    for i, (dim, nm, mm) in enumerate(key, 1):
        m = m & mm
        add(dim, f'L{i}', f'第{i}级 {nm}', '阶梯累加', V[m])
    return pd.DataFrame(rows)


def show_table(D):
    cols = ['编号', '档次', '笔数', '每笔净', '毛收益', '平均成本bp',
            '胜率', '盈亏比', '样本内每笔', '样本外每笔']
    fmt = {'每笔净': '{:.4f}', '毛收益': '{:.4f}', '平均成本bp': '{:.1f}',
           '胜率': '{:.2f}', '盈亏比': '{:.2f}', '样本内每笔': '{:.4f}',
           '样本外每笔': '{:.4f}'}
    rows = []
    for _, r in D.iterrows():
        row = {'编号': str(r['编号']), '档次': str(r['档次']),
               '笔数': f'{int(r["笔数"]):,}' if r['笔数'] > 0 else '0'}
        for c, f in fmt.items():
            row[c] = '—' if pd.isna(r[c]) else f.format(r[c])
        rows.append(row)

    def width(s):
        return sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 1 for ch in str(s))

    w = {c: max(width(c), max(width(x[c]) for x in rows)) for c in cols}
    left = {'编号', '档次'}
    print('  '.join(c + ' ' * (w[c] - width(c)) if c in left else ' ' * (w[c] - width(c)) + c
                   for c in cols))
    print('  '.join('-' * w[c] for c in cols))
    for x in rows:
        print('  '.join(x[c] + ' ' * (w[c] - width(x[c])) if c in left
                       else ' ' * (w[c] - width(x[c])) + x[c] for c in cols))


def unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f'{base}_{i}{ext}'):
        i += 1
    return f'{base}_{i}{ext}'


def check_against_official(D):
    if not os.path.isfile(OFFICIAL_CSV):
        return
    off = pd.read_csv(OFFICIAL_CSV, encoding='utf-8-sig')
    cols = ['笔数', '每笔净', '毛收益', '平均成本bp', '胜率', '盈亏比',
            '日等权', '最大回撤', '样本内每笔', '样本外每笔']
    pairs = []
    for _, row in D.iterrows():
        m = off[off['编号'] == row['编号']]
        if m.empty:
            continue
        o = m.iloc[0]
        ok = int(o['笔数']) == int(row['笔数'])
        for c in cols[1:]:
            a, b = row[c], o[c]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) or pd.isna(b) or abs(float(a) - float(b)) > 1e-9:
                ok = False
        if not ok:
            pairs.append(row['编号'])
    if pairs:
        print('注意：与仓库 结果.csv 不一致的行：' + '、'.join(pairs))
    else:
        print(f'核对通过：{len(D)} 行与仓库 V1.0-K0V0Z0M0_20261220/结果.csv 逐项一致'
              '（Z9/L9 需要 top_sig.parquet，本次未含）')


def main():
    ap = argparse.ArgumentParser(description='8848 裸信号 D0 一键跑')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--stocks', type=int, default=None, help='跑前 N 只（非北交所），默认 20')
    g.add_argument('--all', action='store_true', help='跑全库（剔除北交所）')
    ap.add_argument('--kpos', default='2,3,5', help='放行第几根，逗号分隔，默认 2,3,5')
    ap.add_argument('--cross', type=float, default=84.0, help='上穿阈值，默认 84')
    ap.add_argument('--out', default=None, help='输出 CSV 路径（默认放 tools/out/）')
    args = ap.parse_args()

    db = load_db()
    try:
        kpos = tuple(sorted({int(x) for x in args.kpos.replace('，', ',').split(',') if x.strip()}))
    except ValueError:
        sys.exit('错误：--kpos 要写成逗号分隔的数字，例如 2,3,5')
    if not kpos:
        sys.exit('错误：--kpos 不能为空')
    cross = float(args.cross)
    default_params = (kpos == (2, 3, 5) and abs(cross - 84.0) < 1e-9)

    inst = pd.read_parquet(os.path.join(db, 'instruments.parquet'))
    all_codes = inst.loc[inst['board'] != '北交所', 'code'].tolist()
    if args.all:
        codes, mode = all_codes, '全库'
    else:
        n = 20 if args.stocks is None else int(args.stocks)
        if n <= 0:
            sys.exit('错误：--stocks 必须大于 0')
        codes, mode = all_codes[:n], f'前 {n} 只'

    print('=' * 72)
    print('开跑前确认')
    print(f'1 战法：V1.0-K0V0Z0M0（裸信号 D0；本次 kpos={",".join(map(str, kpos))}，上穿={cross:g}）')
    print(f'2 数据：{fingerprint(db, inst)}')
    print(f'3 模型：无（规则回测）；范围：{mode}（剔北交所）；成本：1万元/笔、滑点单边5bp')
    print('=' * 72)
    print(f'开始读取数据，共 {len(codes)} 只股票……', flush=True)

    V, skip, elapsed = extract(db, codes, kpos, cross)
    D = build_table(V)
    print()
    show_table(D)
    d0 = D.iloc[0]
    print(f'\nD0 裸信号：笔数 {int(d0["笔数"]):,}，每笔净 {d0["每笔净"]:.4f}%，'
          f'毛 {d0["毛收益"]:.4f}%，成本 {d0["平均成本bp"]:.1f}bp，'
          f'胜率 {d0["胜率"]:.2f}%，盈亏比 {d0["盈亏比"]:.2f}，'
          f'样本内 {d0["样本内每笔"]:.4f}%，样本外 {d0["样本外每笔"]:.4f}%')
    print(f'剔除计数：买不进 {skip["no_fill"]:,}，到期卖不出 {skip["un_sold"]:,}，'
          f'1万元买不起100股 {skip["tiny"]:,}')
    print('（金额列单位 %；最后一列沿用仓库列名 过26bp，意思是每笔净>0）')

    if args.out:
        out = args.out if os.path.isabs(args.out) else os.path.join(os.getcwd(), args.out)
    else:
        tag = ''.join(map(str, kpos))
        mode_file = '全库' if args.all else f'小样本_{len(codes)}只'
        if default_params:
            name = '全库_基线.csv' if args.all else f'小样本_{len(codes)}只.csv'
        else:
            name = f'{mode_file}_kpos{tag}_cross{cross:g}.csv'
        out = os.path.join(ROOT, 'tools', 'out', name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    out = unique_path(out)
    D.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'\n用时 {elapsed:.0f} 秒；结果表已保存：{out}')

    if args.all and default_params:
        check_against_official(D)
    print('\nOK')


if __name__ == '__main__':
    main()
