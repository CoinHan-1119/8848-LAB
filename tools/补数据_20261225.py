# -*- coding: utf-8 -*-
"""8848 考试版数据补齐：用新浪日线 + 新浪 qfq.js 补 2026-12-18 之后的交易日。

脚本版本：V1.0
原则：
  1. 原始库只读，不覆盖；新版本目录用硬链接复制，只替换有新增行的文件。
  2. 只用现有数据源（新浪，与 data_lib 的 SRC_PRIORITY 首位同源）。
  3. 重叠日逐字段核对；补出的行写清来源、行数、规则，可回滚。
  4. 前复权因子按 qfq.js 曲线缩放到原库 12-17 的因子口径，保证价格连续、不产生假跳空。

用法：
  python3 tools/补数据_20261225.py --limit 30 --out /tmp/test_db   # 小样本试跑
  python3 tools/补数据_20261225.py                                  # 全量补数
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from py_mini_racer import MiniRacer
from akshare.stock.cons import hk_js_decode

BASE = Path('/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.3/A股回测数据库_V1.2')
DEFAULT_OUT = Path('/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.4/A股回测数据库_V1.3_20261225')
START = '2026-12-18'
END = '2026-12-25'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36'
HEADERS = {'User-Agent': UA, 'Referer': 'https://finance.sina.com.cn'}
HIST_URL = 'https://finance.sina.com.cn/realstock/company/{sym}/hisdata_klc2/klc_kl.js'
QFQ_URL = 'https://finance.sina.com.cn/realstock/company/{sym}/qfq.js'
EM_URL = 'https://datacenter-web.eastmoney.com/api/data/v1/get'
EM_HEADERS = {'User-Agent': UA, 'Referer': 'https://data.eastmoney.com/'}

_tls = threading.local()


def sym_of(code):
    code = str(code).zfill(6)
    if code.startswith(('600', '601', '603', '605', '688', '689')):
        return 'sh' + code
    if code.startswith(('000', '001', '002', '003', '300', '301', '302')):
        return 'sz' + code
    return 'bj' + code


def decoder():
    if not hasattr(_tls, 'ctx'):
        ctx = MiniRacer()
        ctx.eval(hk_js_decode)
        _tls.ctx = ctx
    return _tls.ctx


def get(url, tries=4, timeout=20):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and r.text.strip():
                return r
            last = f'status={r.status_code}'
        except Exception as exc:
            last = f'{type(exc).__name__}: {exc}'
        time.sleep(0.3 * (2 ** k) + 0.2)
    raise RuntimeError(last)


def fetch_hist(code):
    r = get(HIST_URL.format(sym=sym_of(code)))
    payload = r.text.split('=', 1)[1].split(';')[0].strip().strip('"')
    d = decoder().call('d', payload)
    df = pd.DataFrame(d)
    df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()
    for c in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        df[c] = pd.to_numeric(df.get(c), errors='coerce')
    df = df.dropna(subset=['date']).drop_duplicates('date', keep='last').sort_values('date')
    return df.set_index('date')[['open', 'high', 'low', 'close', 'volume', 'amount']]


def fetch_qfq(code):
    r = get(QFQ_URL.format(sym=sym_of(code)))
    t = r.text
    s, e = t.find('{'), t.rfind('}')
    if s < 0 or e <= s:
        return None
    js = json.loads(t[s:e + 1])
    rows = js.get('data') or []
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df['d'] = pd.to_datetime(df['d'], errors='coerce').dt.normalize()
    df['f'] = pd.to_numeric(df['f'], errors='coerce')
    df = df.dropna(subset=['d', 'f'])
    df = df[df['f'] > 0].sort_values('d').drop_duplicates('d', keep='last')
    return df.reset_index(drop=True)


def lookup_factor(df, dates):
    if df is None or len(df) == 0:
        return np.ones(len(dates))
    d = df['d'].values
    f = df['f'].values
    pos = np.searchsorted(d, np.array(dates, dtype='datetime64[ns]'), side='right') - 1
    out = np.empty(len(dates))
    valid = pos >= 0
    out[valid] = f[pos[valid]]
    out[~valid] = f[0]
    return out


def fetch_names():
    rows = []
    page = 1
    pages = 1
    while page <= pages:
        p = {
            'reportName': 'RPT_IPO_ABSTOCK',
            'columns': 'SECURITY_CODE,CHANGE_DATE,CHANGE_AFTER_FN,SECUCODE',
            'quoteColumns': '', 'filter': '(SECUCODE=*)', 'pageNumber': page, 'pageSize': 500,
            'sortTypes': 1, 'sortColumns': 'CHANGE_DATE', 'source': 'QuoteWeb', 'client': 'WEB',
        }
        r = requests.get(EM_URL, headers=EM_HEADERS, params=p, timeout=25)
        r.raise_for_status()
        js = r.json()
        if not js.get('success'):
            raise RuntimeError(f'name api: {js}')
        res = js['result']
        pages = int(res.get('pages', 1))
        rows.extend(res.get('data') or [])
        page += 1
    df = pd.DataFrame(rows)
    df = df.rename(columns={'SECURITY_CODE': 'code', 'CHANGE_DATE': 'change_date',
                            'CHANGE_AFTER_FN': 'name'})
    df['code'] = df['code'].astype(str).str.zfill(6)
    df['change_date'] = pd.to_datetime(df['change_date'], errors='coerce').dt.normalize()
    df['name'] = df['name'].astype(str).str.strip()
    df = df.dropna(subset=['change_date']).sort_values(['code', 'change_date'])
    return df


def round_half_up(x, nd=2):
    s = 10.0 ** nd
    return np.floor(x * s + 0.5 + 1e-12) / s


def st_of(names, code, fallback):
    nm = names.get(code)
    if nm is None or len(nm) == 0:
        return fallback
    active = nm['name'].iloc[-1]
    return bool(('ST' in active.upper()) or ('PT' in active.upper())), active


def limit_pct_of(board, is_st, list_date, date, cal):
    if board == '北交所':
        return 0.30, 'bj_30'
    if board == '科创板':
        return 0.20, 'star_20'
    if board == '创业板':
        return 0.20, 'chinext_20'
    if pd.notna(list_date):
        days = int(np.searchsorted(cal, np.datetime64(pd.Timestamp(date)), side='right')
                   - np.searchsorted(cal, np.datetime64(pd.Timestamp(list_date)), side='left')) - 1
        if 0 <= days < 5:
            return np.nan, 'ipo_no_limit_5d'
    return (0.05, 'st_5') if is_st else (0.10, 'main_10')


def build_one(code, univ, names_by_code, cal):
    try:
        base_raw = pd.read_parquet(BASE / 'daily_raw' / f'{code}.parquet')
        base_qfq = pd.read_parquet(BASE / 'daily_qfq' / f'{code}.parquet')
        base_raw['date'] = pd.to_datetime(base_raw['date'])
        base_qfq['date'] = pd.to_datetime(base_qfq['date'])
        base_raw = base_raw.set_index('date').sort_index()
        base_qfq = base_qfq.set_index('date').sort_index()
        last_date = base_raw.index.max()
        valid = base_raw['close'].notna()
        if not valid.any():
            return dict(code=code, status='no_base_price')
        last_valid = base_raw.index[valid][-1]

        hist = fetch_hist(code)
        qf = fetch_qfq(code)

        # 重叠核对：近 20 个交易日
        tail = base_raw.loc[:last_valid].tail(20)
        common = tail.index.intersection(hist.index)
        diffs = []
        for d in common:
            for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
                a, b = tail.at[d, col], hist.at[d, col]
                if pd.isna(a) and pd.isna(b):
                    continue
                if pd.isna(a) or pd.isna(b):
                    diffs.append((str(d.date()), col, a, b))
                    continue
                tol = max(1e-6, abs(float(a)) * 1e-8)
                if abs(float(a) - float(b)) > tol:
                    diffs.append((str(d.date()), col, float(a), float(b)))

        new = hist[(hist.index > last_date) & (hist.index <= pd.Timestamp(END))].copy()
        if new.empty:
            return dict(code=code, status='no_new', overlap=len(common), diffs=diffs)

        f_old = float(base_qfq.at[last_valid, 'adj_factor'])
        f_js_last = float(lookup_factor(qf, [last_valid])[0])
        f_js_new = lookup_factor(qf, list(new.index))
        f_new = f_js_new * f_old / f_js_last

        board = str(univ.get('board') or '')
        list_date = univ.get('list_date')
        fallback_st = bool(base_raw.at[last_valid, 'is_st'])
        fallback_name = str(univ.get('name') or '')
        nm = names_by_code.get(code)
        prev_close = float(base_raw.at[last_valid, 'close'])
        prev_factor = f_old
        fs_last = base_raw['float_shares'].dropna()
        fs = float(fs_last.iloc[-1]) if len(fs_last) else np.nan

        raw_rows, qfq_rows = [], []
        for k, (d, row) in enumerate(new.iterrows()):
            # 当日名称 / ST：只认 12-17 之后新发生的名称变更；没有新变更就沿用库内状态
            is_st = fallback_st
            if nm is not None and len(nm):
                sub = nm[(nm['change_date'] > last_valid) & (nm['change_date'] <= d)]
                if len(sub):
                    active = str(sub.sort_values('change_date')['name'].iloc[-1])
                    is_st = ('ST' in active.upper()) or ('PT' in active.upper())
            pct, rule = limit_pct_of(board, is_st, list_date, d, cal)
            factor = float(f_new[k])
            limit_ref = prev_close * factor / prev_factor
            if np.isfinite(pct):
                up_px = float(round_half_up(limit_ref * (1 + pct), 2))
                dn_px = float(round_half_up(limit_ref * (1 - pct), 2))
            else:
                up_px = dn_px = np.nan
            o, h, l, c = (float(row['open']), float(row['high']),
                          float(row['low']), float(row['close']))
            vol, amt = float(row['volume']), float(row['amount'])
            zero = not np.isfinite(vol) or vol <= 0
            tradable = bool(np.isfinite(o) and np.isfinite(c) and np.isfinite(vol) and vol > 0)
            raw_rows.append({
                'date': d, 'open': o, 'high': h, 'low': l, 'close': c, 'pre_close': prev_close,
                'volume': vol, 'amount': amt, 'float_shares': fs,
                'float_shares_status': 'ok' if np.isfinite(fs) else 'missing',
                'turnover_pct': (vol / fs * 100.0) if (np.isfinite(fs) and fs > 0) else np.nan,
                'turnover_status': ('zero_volume' if zero else ('ok' if np.isfinite(fs) else 'missing_float_shares')),
                'is_st': bool(is_st), 'is_suspended': False, 'is_zero_volume': bool(zero),
                'unresolved': False, 'tradable': tradable,
                'limit_pct': pct, 'limit_rule': rule,
                'limit_up': bool(np.isfinite(up_px) and c >= up_px - 0.005),
                'limit_down': bool(np.isfinite(dn_px) and c <= dn_px + 0.005),
                'reconcile_status': 'delta_sina', 'price_source': 'sina',
                'volume_source': 'sina', 'amount_source': 'sina',
            })
            qfq_rows.append({
                'date': d, 'adj_factor': factor,
                'qfq_open': o / factor, 'qfq_high': h / factor,
                'qfq_low': l / factor, 'qfq_close': c / factor,
                'factor_source': '外部',
            })
            prev_close = c
            prev_factor = factor

        raw = pd.DataFrame(raw_rows)
        qfq = pd.DataFrame(qfq_rows)
        factor_changed = bool(abs(float(f_new[0]) - f_old) > 1e-12)
        return dict(code=code, status='ok', raw=raw, qfq=qfq, overlap=len(common), diffs=diffs,
                    factor_changed=factor_changed, new_event=bool(abs(f_js_new[0] - f_js_last) > 1e-12))
    except Exception as exc:
        return dict(code=code, status='fail', error=f'{type(exc).__name__}: {exc}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    out = Path(args.out)

    inst = pd.read_parquet(BASE / 'instruments.parquet')
    inst['code'] = inst['code'].astype(str).str.zfill(6)
    codes = inst['code'].tolist()
    if args.limit:
        codes = codes[:args.limit]
    univ = inst.set_index('code').to_dict('index')
    cal = pd.read_parquet(BASE / 'inputs/trading_calendar.parquet')['trade_date']
    cal = pd.to_datetime(cal).sort_values().values.astype('datetime64[ns]')

    print(f'[1/4] 抓历史名称变更（东财）…', flush=True)
    names = fetch_names()
    names_by_code = {c: g[['change_date', 'name']].reset_index(drop=True)
                     for c, g in names.groupby('code', sort=False)}
    print(f'  名称记录 {len(names):,} 行，覆盖 {len(names_by_code):,} 只', flush=True)

    print(f'[2/4] 抓新浪日线 / qfq.js，{len(codes):,} 只，{args.workers} 线程…', flush=True)
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_one, c, univ[c], names_by_code, cal): c for c in codes}
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if done % 200 == 0 or done == len(codes):
                print(f'  {done}/{len(codes)}  {time.time()-t0:.0f}s', flush=True)

    ok = [r for r in results if r['status'] == 'ok']
    fails = [r for r in results if r['status'] == 'fail']
    no_new = [r for r in results if r['status'] in ('no_new', 'no_base_price')]
    mismatch = [r for r in results if r.get('diffs')]
    print(f'  有新增行 {len(ok):,} 只；无新增 {len(no_new):,}；失败 {len(fails):,}；'
          f'重叠不一致 {len(mismatch):,}', flush=True)
    if fails:
        print('  失败样例：', fails[:5], flush=True)
    if mismatch:
        print('  不一致样例：', mismatch[:3], flush=True)

    delta_raw = pd.concat([r['raw'] for r in ok], ignore_index=True) if ok else pd.DataFrame()
    delta_qfq = pd.concat([r['qfq'] for r in ok], ignore_index=True) if ok else pd.DataFrame()
    dates = sorted(delta_raw['date'].unique()) if len(delta_raw) else []
    print(f'  新增行 {len(delta_raw):,}，日期 {[str(pd.Timestamp(d).date()) for d in dates]}', flush=True)

    # OHLC 自检
    bad = 0
    if len(delta_raw):
        bad = int(((delta_raw['high'] < delta_raw[['open', 'close']].max(axis=1) - 1e-9)
                   | (delta_raw['low'] > delta_raw[['open', 'close']].min(axis=1) + 1e-9)
                   | (delta_raw['high'] < delta_raw['low'] - 1e-9)
                   | (delta_raw[['open', 'high', 'low', 'close']] <= 0).any(axis=1)).sum())
    print(f'  OHLC 逻辑错误 {bad} 行', flush=True)

    if args.limit:
        print('小样本模式，不复制数据库。样例：')
        if ok:
            print(ok[0]['raw'].head().to_string())
            print(ok[0]['qfq'].head().to_string())
        return

    print(f'[3/4] 建新版本目录（硬链接复制，原库不动）→ {out}', flush=True)
    if out.exists():
        if not args.force:
            sys.exit(f'目录已存在：{out}；要重跑请加 --force')
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    os.system(f'cp -al "{BASE}" "{out}"')

    cat_cols = ['float_shares_status', 'turnover_status', 'limit_rule', 'reconcile_status',
                'price_source', 'volume_source', 'amount_source']
    for k, r in enumerate(ok):
        code = r['code']
        rp = out / 'daily_raw' / f'{code}.parquet'
        qp = out / 'daily_qfq' / f'{code}.parquet'
        base_raw = pd.read_parquet(BASE / 'daily_raw' / f'{code}.parquet')
        base_qfq = pd.read_parquet(BASE / 'daily_qfq' / f'{code}.parquet')
        new_raw = pd.concat([base_raw, r['raw']], ignore_index=True)
        new_qfq = pd.concat([base_qfq, r['qfq']], ignore_index=True)
        for c in cat_cols:
            if isinstance(base_raw[c].dtype, pd.CategoricalDtype):
                cats = list(base_raw[c].cat.categories)
                for v in new_raw[c].dropna().unique():
                    if v not in cats:
                        cats.append(v)
                new_raw[c] = new_raw[c].astype(pd.CategoricalDtype(cats))
        tmp = rp.with_suffix('.parquet.tmp')
        new_raw.to_parquet(tmp, index=False, compression='zstd', compression_level=6)
        os.replace(tmp, rp)
        tmp = qp.with_suffix('.parquet.tmp')
        new_qfq.to_parquet(tmp, index=False, compression='zstd', compression_level=6)
        os.replace(tmp, qp)
        if (k + 1) % 500 == 0:
            print(f'  写入 {k+1}/{len(ok)}', flush=True)

    # 交易日历
    cal_df = pd.read_parquet(BASE / 'inputs/trading_calendar.parquet')
    col = cal_df.columns[0]
    all_dates = pd.to_datetime(cal_df[col]).tolist() + [pd.Timestamp(d) for d in dates]
    cal_df = pd.DataFrame({col: pd.to_datetime(sorted(set(all_dates)))})
    tmp = out / 'inputs' / 'trading_calendar.parquet.tmp'
    cal_df.to_parquet(tmp, index=False, compression='zstd')
    os.replace(tmp, out / 'inputs' / 'trading_calendar.parquet')

    # instruments 最后日期
    inst2 = pd.read_parquet(BASE / 'instruments.parquet')
    inst2['code'] = inst2['code'].astype(str).str.zfill(6)
    upd = {r['code']: pd.Timestamp(r['raw']['date'].max()) for r in ok}
    for c, d in upd.items():
        m = inst2['code'] == c
        inst2.loc[m, 'last_date'] = d
        inst2.loc[m, 'last_trade_date'] = d
    tmp = out / 'instruments.parquet.tmp'
    inst2.to_parquet(tmp, index=False, compression='zstd')
    os.replace(tmp, out / 'instruments.parquet')

    # meta
    meta = json.loads((BASE / 'meta.json').read_text(encoding='utf-8'))
    meta['version'] = 'V1.3'
    meta['built_at'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S %z')
    meta['date_ranges']['overall_end'] = END
    meta['date_ranges']['current_end'] = END
    meta['counts']['rows_total'] = int(meta['counts'].get('rows_total', 0) + len(delta_raw))
    meta['counts']['limit_up_rows'] = int(meta['counts'].get('limit_up_rows', 0) + int(delta_raw['limit_up'].sum()))
    meta['counts']['limit_down_rows'] = int(meta['counts'].get('limit_down_rows', 0) + int(delta_raw['limit_down'].sum()))
    meta['counts']['st_rows'] = int(meta['counts'].get('st_rows', 0) + int(delta_raw['is_st'].sum()))
    meta['counts']['zero_volume_rows'] = int(meta['counts'].get('zero_volume_rows', 0) + int(delta_raw['is_zero_volume'].sum()))
    meta['patch'] = {
        'base_version': 'V1.2', 'start': START, 'end': END,
        'source': '新浪日线 hisdata_klc2 + 新浪 qfq.js（与 data_lib 首选源同源）',
        'stocks_updated': len(ok), 'rows_added': int(len(delta_raw)),
        'ohcl_bad_rows': bad, 'overlap_mismatch_stocks': len(mismatch),
    }
    tmp = out / 'meta.json.tmp'
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, out / 'meta.json')

    # 补丁说明
    doc = f"""# 数据补丁说明 V1.0（考试版）

- 基线库：`{BASE}`（V1.2，最后交易日 2026-12-17，只读未改）
- 新版本：`{out}`（V1.3，最后交易日 {END}）
- 补的交易日：{', '.join(str(pd.Timestamp(d).date()) for d in dates)}
- 新增行数：{len(delta_raw):,}；涉及股票：{len(ok):,} 只；无新增（退市/停牌）：{len(no_new):,} 只
- 数据源：新浪不复权日线 `hisdata_klc2` + 新浪 `qfq.js` 复权因子；与 data_lib 的首选源同源
- 字段规则：pre_close=上一有效收盘；涨跌停按库内 board/ST 规则与 `round_half_up`；前复权因子按 qfq.js 曲线缩放到原库 12-17 的因子口径
- 校验：重叠近 20 个交易日逐字段核对，不一致股票 {len(mismatch)} 只；新增行 OHLC 逻辑错误 {bad} 行
- 回滚：删除 `{out}` 即可，原库 `{BASE}` 未被修改
"""
    (out / '数据补丁说明_V1.0.md').write_text(doc, encoding='utf-8')
    print(f'[4/4] 完成：{out}', flush=True)
    print(f'  新增行 {len(delta_raw):,}，股票 {len(ok):,}，OHLC 错误 {bad}，重叠不一致 {len(mismatch)}', flush=True)


if __name__ == '__main__':
    main()
