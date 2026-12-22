# -*- coding: utf-8 -*-
"""
8848 战法 第 0 级裸信号 —— 次日胜率（云端组 V1.2）
规格来源：用户下发规格 / method/本地组_双轨规格书_第0级裸信号_V1.1.md
只按规格实现，不加任何过滤、不做任何调参。
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.signal import lfilter

DATA = "/trae/shared/agv2_164df6cf15939cd0bae5390379969983c90b36d0/data_lib_v1.3/A股回测数据库_V1.2"
OUT_DIR = "/workspace/8848-LAB-rbf8niru/charts/data"
START = pd.Timestamp("2019-01-01")
END = pd.Timestamp("2026-12-17")
WARMUP = 250
THRESH = 84.0

SUMMARY_OUT = os.path.join(OUT_DIR, "8848_第0级裸信号_胜率_云端组_V1.2.csv")
YEARLY_OUT = os.path.join(OUT_DIR, "8848_第0级裸信号_分年胜率_云端组_V1.2.csv")
SHARED_OUT = "/home/trae/shared/8848_dual"


def sma_tdx(x, n, m):
    """通达信 SMA：Y = (M*X + (N-M)*Y_prev)/N，序列第一个值直接取 X。"""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    a = m / n
    b = 1.0 - a
    y, _ = lfilter([a], [1.0, -b], x, zi=[b * x[0]])
    return y


def compute_brick(close, high, low):
    s_c = pd.Series(close)
    s_h = pd.Series(high)
    s_l = pd.Series(low)
    llv = s_l.rolling(4, min_periods=1).min().to_numpy()
    hhv = s_h.rolling(4, min_periods=1).max().to_numpy()
    denom = hhv - llv
    rsv = np.full(len(close), np.nan)
    ok = denom > 0
    rsv[ok] = (close[ok] - llv[ok]) / denom[ok] * 100.0
    fast = sma_tdx(rsv, 4, 1)
    slow = sma_tdx(sma_tdx(rsv, 6, 1), 6, 1)
    brick = np.maximum(fast + slow - 14.0, 0.0)
    return brick


def main():
    files = sorted(glob.glob(os.path.join(DATA, "daily_qfq", "*.parquet")))
    print("qfq files:", len(files))

    sig_rows = []      # (date, win_bool)
    sig_in_range = 0
    sig_excluded = 0
    bench_rows = []    # (date, win_bool)
    brick_nan_stocks = 0
    brick_all_nan_stocks = 0
    rows_dropped_invalid = 0
    sig_in_warmup = 0

    for k, fq in enumerate(files):
        fr = fq.replace(os.sep + "daily_qfq" + os.sep, os.sep + "daily_raw" + os.sep)
        q = pd.read_parquet(fq, columns=["date", "qfq_open", "qfq_high", "qfq_low", "qfq_close"])
        r = pd.read_parquet(fr, columns=["date", "is_suspended"])
        if len(q) != len(r) or not (q["date"].to_numpy() == r["date"].to_numpy()).all():
            raise RuntimeError("date misaligned: " + os.path.basename(fq))

        dates_all = q["date"].to_numpy()
        o_all = q["qfq_open"].to_numpy(dtype=float)
        c_all = q["qfq_close"].to_numpy(dtype=float)
        h_all = q["qfq_high"].to_numpy(dtype=float)
        l_all = q["qfq_low"].to_numpy(dtype=float)
        susp_all = r["is_suspended"].fillna(False).to_numpy(dtype=bool)

        # 交易日序列 = 剔除停牌行（一字板不算停牌，仍留在交易日序列）
        idx_tradable = np.flatnonzero(~susp_all)

        # 清洗 1 + 新增第 4 条：
        # 停牌行剔除；最高价=最低价的一字板 K 线视同停牌剔除，不参与砖柱递推。
        # 该剔除只作用于砖柱计算序列，不改变胜率判定用的交易日（不改变 T+1 顺延）。
        keep_brick = (~susp_all) & (h_all != l_all)
        idx_brick = np.flatnonzero(keep_brick)
        h = h_all[idx_brick]
        l = l_all[idx_brick]
        c = c_all[idx_brick]
        d = dates_all[idx_brick]

        brick = compute_brick(c, h, l)
        if np.isnan(brick).any():
            brick_nan_stocks += 1
            if np.isnan(brick).all():
                brick_all_nan_stocks += 1

        # 清洗 2：每股前 250 个交易日为预热期（按剔除停牌后的交易日计，一字板算交易日）
        trad_rank = np.searchsorted(idx_tradable, idx_brick)
        n_clean = len(d)
        valid_bar = trad_rank >= WARMUP

        # 清洗 3：收盘价 <=0 或缺失的行剔除（本数据中仅缺失）
        bad_close = np.isnan(c) | (c <= 0)
        rows_dropped_invalid += int((np.isnan(c_all[idx_tradable]) | (c_all[idx_tradable] <= 0)).sum())

        # 信号：上穿 84（前一根 BRICK < 84 且本根 BRICK >= 84）
        cross = np.zeros(n_clean, dtype=bool)
        if n_clean > 1:
            prev = brick[:-1]
            cur = brick[1:]
            cross[1:] = (prev < THRESH) & (cur >= THRESH)

        # 基准：全市场所有股票-日，当日与次日都有有效前复权开、收盘价
        # （使用完整日线序列，不剔停牌、不剔任何其他）
        n_all = len(dates_all)
        if n_all > 1:
            o0, c0 = o_all[:-1], c_all[:-1]
            o1, c1 = o_all[1:], c_all[1:]
            ok_b = (
                ~np.isnan(o0) & (o0 > 0) & ~np.isnan(c0) & (c0 > 0)
                & ~np.isnan(o1) & (o1 > 0) & ~np.isnan(c1) & (c1 > 0)
            )
            d0 = dates_all[:-1]
            in_rng = (d0 >= START.to_datetime64()) & (d0 <= END.to_datetime64())
            ok_b &= in_rng
            if ok_b.any():
                win_b = (c1[ok_b] > o1[ok_b]) & (c1[ok_b] > c0[ok_b])
                bench_rows.append(pd.DataFrame({"date": d0[ok_b], "win": win_b}))

        # 信号样本（区间内、预热期外、收盘有效）
        sig_mask = cross & valid_bar & (~bad_close)
        # 预热期内的上穿不计入样本
        sig_in_warmup += int((cross & (~valid_bar)).sum())
        sig_idx_clean = np.flatnonzero(sig_mask)
        if len(sig_idx_clean) == 0:
            continue
        sig_dates = d[sig_idx_clean]
        in_rng = (sig_dates >= START.to_datetime64()) & (sig_dates <= END.to_datetime64())
        sig_idx_clean = sig_idx_clean[in_rng]
        sig_dates = sig_dates[in_rng]
        sig_in_range += len(sig_idx_clean)

        # 把砖柱序列索引映射回完整日历位置
        pos_full = idx_brick[sig_idx_clean]
        for j, pf in enumerate(pos_full):
            t_close = c_all[pf]
            # T+1：先看完整日历的下一个交易日；若停牌，顺延到下一个可交易日，只顺延一次
            p1 = pf + 1
            if p1 >= n_all:
                sig_excluded += 1
                continue
            if susp_all[p1]:
                # 严格只顺延一次：只看 T+1 之后紧邻的这一个交易日；
                # 若该日仍停牌或缺失，直接剔除，不再往后找。
                p2 = p1 + 1
                if p2 >= n_all or susp_all[p2]:
                    sig_excluded += 1
                    continue
                p1 = p2
            t1_o = o_all[p1]
            t1_c = c_all[p1]
            if (np.isnan(t1_o) or t1_o <= 0 or np.isnan(t1_c) or t1_c <= 0
                    or np.isnan(t_close) or t_close <= 0):
                sig_excluded += 1
                continue
            win = (t1_c > t1_o) and (t1_c > t_close)
            sig_rows.append((dates_all[pf], win))

        if (k + 1) % 500 == 0:
            print("processed", k + 1)

    # 汇总
    sig_df = pd.DataFrame(sig_rows, columns=["date", "win"])
    bench_df = pd.concat(bench_rows, ignore_index=True)

    sig_n = len(sig_df)
    sig_win_rate = float(sig_df["win"].mean()) if sig_n else np.nan
    bench_n = len(bench_df)
    bench_win_rate = float(bench_df["win"].mean()) if bench_n else np.nan
    excess_pp = (sig_win_rate - bench_win_rate) * 100.0

    summary = pd.DataFrame([
        {"sample": "sig", "n": sig_n, "win_rate": sig_win_rate,
         "bench_n": bench_n, "bench_win_rate": bench_win_rate, "excess_pp": excess_pp},
        {"sample": "base", "n": bench_n, "win_rate": bench_win_rate,
         "bench_n": bench_n, "bench_win_rate": bench_win_rate, "excess_pp": 0.0},
    ])

    # 分年
    sig_df["year"] = pd.to_datetime(sig_df["date"]).dt.year
    bench_df["year"] = pd.to_datetime(bench_df["date"]).dt.year
    years = sorted(set(bench_df["year"].unique()) | set(sig_df["year"].unique()))
    yearly = []
    for y in years:
        s = sig_df[sig_df["year"] == y]
        b = bench_df[bench_df["year"] == y]
        sn, bn = len(s), len(b)
        sw = float(s["win"].mean()) if sn else np.nan
        bw = float(b["win"].mean()) if bn else np.nan
        yearly.append({"year": int(y), "sig_n": sn, "sig_win": sw,
                       "bench_n": bn, "bench_win": bw,
                       "excess_pp": (sw - bw) * 100.0 if sn and bn else np.nan})
    yearly = pd.DataFrame(yearly)

    os.makedirs(OUT_DIR, exist_ok=True)
    summary.to_csv(SUMMARY_OUT, index=False, encoding="utf-8-sig")
    yearly.to_csv(YEARLY_OUT, index=False, encoding="utf-8-sig")

    print("=== SUMMARY ===")
    print(summary.to_string(index=False))
    print("=== YEARLY ===")
    print(yearly.to_string(index=False))
    print("=== SELF CHECK ===")
    print("sig_n:", sig_n, "bench_n:", bench_n, "ratio:", sig_n / bench_n if bench_n else np.nan)
    print("yearly sig_n sum:", int(yearly["sig_n"].sum()), "== total:", int(yearly["sig_n"].sum()) == sig_n)
    print("years with sig_n==0:", yearly.loc[yearly["sig_n"] == 0, "year"].tolist())
    print("stocks with any NaN BRICK:", brick_nan_stocks, "/ all-NaN:", brick_all_nan_stocks)
    print("signals in range (before T+1 validity):", sig_in_range, "excluded:", sig_excluded,
          "evaluated:", sig_n, "warmup-cross:", sig_in_warmup)
    print("rows dropped close<=0/NaN:", rows_dropped_invalid)
    print("saved:", SUMMARY_OUT)
    print("saved:", YEARLY_OUT)

    # 复制到共享目录，供仓库侧入库
    import shutil
    os.makedirs(SHARED_OUT, exist_ok=True)
    for src in (SUMMARY_OUT, YEARLY_OUT):
        dst = os.path.join(SHARED_OUT, os.path.basename(src))
        shutil.copyfile(src, dst)
        print("copied:", dst)


if __name__ == "__main__":
    main()
