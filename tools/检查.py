# -*- coding: utf-8 -*-
"""8848 仓库自检：12 条硬检查，任何一条不满足就退出码 1。

用法：
    python3 tools/检查.py
    FS_DB=/path/to/A股回测数据库_V1.2 python3 tools/检查.py

设计原则：不满足就报错退出，不打印 OK 蒙混。缺数据目录、过滤后 0 笔、
条目数对不上、口径与文档不一致，全部算失败。
"""
import os
import re
import sys
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VER = 'V1.0-K0V0Z0M0_20261220'
CSV = os.path.join(ROOT, VER, '结果.csv')
CARD = os.path.join(ROOT, VER, '规格卡.md')
DB = os.environ.get('FS_DB', '')
fails = []


def chk(name, cond, detail=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (('' if cond else (' :: ' + detail))))
    if not cond:
        fails.append(name)
    return cond


def read_csv():
    if not os.path.isfile(CSV):
        return None
    with open(CSV, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


rows = read_csv()

# 1 数据目录
if chk('1 数据目录存在（FS_DB）', bool(DB) and os.path.isdir(DB),
       'FS_DB=%r 不是目录；请设 FS_DB 指向 A股回测数据库_V1.2' % DB):
    # 2 必需子路径
    need = ['daily_qfq', 'daily_raw', 'instruments.parquet']
    miss = [n for n in need if not os.path.exists(os.path.join(DB, n))]
    chk('2 数据子目录齐全', not miss, '缺少 ' + ','.join(miss))
else:
    chk('2 数据子目录齐全', False, '上一条失败，跳过即算失败')

# 3 结果表存在且列齐
cols = ['维度', '编号', '档次', '类型', '笔数', '每笔净', '毛收益', '平均成本bp',
        '胜率', '盈亏比', '日等权', '最大回撤', '样本内每笔', '样本外每笔']
chk('3 结果.csv 存在且列齐全', bool(rows) and all(c in rows[0] for c in cols),
    '缺列 ' + ','.join([c for c in cols if not rows or c not in rows[0]]))

# 4 条目数
chk('4 结果.csv 共 19 行（1 基准 + 9 单条 + 9 阶梯）', bool(rows) and len(rows) == 19,
    '实际 %d 行' % (len(rows) if rows else 0))

# 5 基准笔数
base = [r for r in rows if r['类型'] == '单独加' and r['编号'] == 'D0'] if rows else []
chk('5 基准笔数 ≥ 10000', bool(base) and int(base[0]['笔数']) >= 10000,
    '基准笔数=%s' % (base[0]['笔数'] if base else '缺'))

# 6 任何一行笔数为 0 即失败（过滤后没样本还叫通过）
zeros = [r['档次'] for r in rows if int(r['笔数']) <= 0] if rows else ['无表']
chk('6 每行笔数 > 0', not zeros, '零样本：' + ','.join(zeros[:3]))

# 7 阶梯保留率不增
lad = [r for r in rows if r['类型'] == '阶梯累加'] if rows else []
rr = [float(r['保留率']) for r in lad]
chk('7 阶梯保留率单调不增', len(rr) >= 2 and all(rr[i] >= rr[i + 1] for i in range(len(rr) - 1)),
    '保留率 ' + '→'.join('%.2f' % x for x in rr))

# 8 每笔 = 毛 − 成本
bad = []
for r in rows or []:
    d = abs(float(r['每笔净']) - (float(r['毛收益']) - float(r['平均成本bp']) / 100))
    if d > 0.02:
        bad.append(r['编号'])
chk('8 每笔净 = 毛收益 − 平均成本', not bad, '不一致：' + ','.join(bad[:3]))

# 9 样本内外都有数
bad2 = [r['编号'] for r in (rows or []) if not r['样本内每笔'] or not r['样本外每笔']]
chk('9 样本内/外每笔均非空', not bad2, '空值：' + ','.join(bad2[:3]))

# 10 规格卡与口径一致
card = open(CARD, encoding='utf-8').read() if os.path.isfile(CARD) else ''
chk('10 规格卡含「第 2、3、5 根」且笔数与结果表一致',
    ('第 2、3、5 根' in card) and bool(base)
    and (('{:,}'.format(int(base[0]['笔数'])) in card) or (base[0]['笔数'] in card)),
    '规格卡笔数未同步' if card else '规格卡缺失')

# 11 手册版本号与文件名一致
mans = [f for f in os.listdir(ROOT) if f.startswith('8848_机器学习流水线技术手册') and f.endswith('.md')]
ok11 = False
det11 = '未找到手册'
for f in mans:
    t = open(os.path.join(ROOT, f), encoding='utf-8').read(4000)
    m = re.search(r'V(\d+\.\d+)', f)
    ok11 = bool(m) and ('V' + m.group(1)) in t
    det11 = f
    if ok11:
        break
chk('11 手册文件名版本号与正文一致', ok11, det11)

# 12 README 索引与目录
rd = open(os.path.join(ROOT, 'README.md'), encoding='utf-8').read() if os.path.isfile(os.path.join(ROOT, 'README.md')) else ''
four = ['规格卡.md', '实验记录.md', '结果.csv', '脚本']
miss4 = [x for x in four if not os.path.exists(os.path.join(ROOT, VER, x))]
chk('12 README 索引了该版本，且文件夹四件齐全', (VER in rd) and not miss4,
    '缺 ' + ','.join(miss4) if miss4 else 'README 未索引')

print('\n结果：%d 条检查，%d 条失败' % (12, len(fails)))
if fails:
    print('失败项：' + '；'.join(fails))
    sys.exit(1)
print('全部通过')
