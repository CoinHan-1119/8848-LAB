# -*- coding: utf-8 -*-
"""一键抓错误报告。

用法：
    python tools/收集错误.py -- python tools/跑8848.py --stocks 20

会把环境信息 + 这条命令的完整报错写进 错误报告.txt；
在 Mac 上会自动用 pbcopy 复制到剪贴板，直接粘贴发出去即可。
"""
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, '错误报告.txt')


def run_text(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (p.stdout or '').strip() or (p.stderr or '').strip()
    except Exception as e:
        return f'（取不到：{e}）'


def env_lines():
    lines = []
    lines.append('==== 环境 ====')
    lines.append('时间: ' + time.strftime('%Y-%m-%d %H:%M:%S'))
    lines.append(f'系统: {platform.platform()} / {platform.machine()}')
    if sys.platform == 'darwin':
        lines.append('macOS: ' + run_text(['sw_vers', '-productVersion']))
        lines.append('芯片: ' + run_text(['sysctl', '-n', 'machdep.cpu.brand_string']))
        mem = run_text(['sysctl', '-n', 'hw.memsize'])
        try:
            lines.append(f'内存: {int(mem) / 1024**3:.1f} GB')
        except ValueError:
            lines.append('内存: ' + mem)
    try:
        free = shutil.disk_usage(os.path.expanduser('~')).free / 1024**3
        lines.append(f'用户目录剩余硬盘: {free:.1f} GB')
    except Exception as e:
        lines.append(f'用户目录剩余硬盘: 取不到（{e}）')
    lines.append(f'Python: {sys.version.split()[0]}（{sys.executable}）')
    in_venv = sys.prefix != getattr(sys, 'base_prefix', sys.prefix)
    lines.append(f'虚拟环境: {"是" if in_venv else "否（可能忘了 source 激活）"}')
    for pkg in ['numpy', 'pandas', 'scikit-learn', 'pyarrow']:
        try:
            lines.append(f'{pkg}: {md.version(pkg)}')
        except md.PackageNotFoundError:
            lines.append(f'{pkg}: 没装')
    lines.append('')
    lines.append('==== 数据 ====')
    db = os.environ.get('FS_DB', '')
    lines.append(f'FS_DB: {db or "（空）"}')
    if db:
        lines.append(f'FS_DB 目录存在: {os.path.isdir(db)}')
        for rel in ['instruments.parquet', 'inputs/trading_calendar.parquet', 'meta.json']:
            lines.append(f'{rel}: {"有" if os.path.isfile(os.path.join(db, rel)) else "缺"}')
        for sub in ['daily_qfq', 'daily_raw']:
            p = os.path.join(db, sub)
            n = sum(1 for f in os.listdir(p) if f.endswith('.parquet')) if os.path.isdir(p) else 0
            lines.append(f'{sub}: {n} 个 parquet')
    else:
        lines.append('（没设 FS_DB，后面一定会报找不到数据）')
    lines.append('')
    lines.append('==== 代码 ====')
    lines.append('仓库目录: ' + ROOT)
    lines.append('git 最近提交: ' + run_text(['git', '-C', ROOT, 'log', '--oneline', '-1']))
    st = run_text(['git', '-C', ROOT, 'status', '--short'])
    lines.append('git 改动: ' + (st.replace('\n', ' | ') if st else '无'))
    for rel in ['requirements.txt', 'tools/跑8848.py', 'tools/收集错误.py',
                'tools/检查.py', 'tools/build_step.py', 'tools/regen_step.py',
                'tools/out/top_sig.parquet']:
        lines.append(f'{rel}: {"有" if os.path.exists(os.path.join(ROOT, rel)) else "缺"}')
    lines.append('')
    return lines


def main():
    argv = sys.argv[1:]
    cmd = argv[1:] if argv and argv[0] == '--' else []
    lines = env_lines()
    rc = None
    if cmd:
        lines.append('==== 命令 ====')
        lines.append(' '.join(cmd))
        lines.append('')
        lines.append('==== 输出（保留最后 400 行） ====')
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            out = (p.stdout or '') + (p.stderr or '')
            rc = p.returncode
            if out:
                print(out, end='')
            kept = out.splitlines()[-400:]
            lines.extend(kept)
            lines.append('')
            lines.append(f'退出码: {rc}')
        except FileNotFoundError as e:
            lines.append(f'命令不存在: {e}')
            rc = 127
    else:
        lines.append('（没有给要抓的命令；本次只收集环境信息）')
    text = '\n'.join(lines) + '\n'
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write(text)
    print('\n---- 错误报告已保存 ----')
    print(REPORT)
    if shutil.which('pbcopy'):
        subprocess.run(['pbcopy'], input=text, text=True)
        print('已复制到剪贴板：直接粘贴发我。')
        print('重点看：最后 30 行（报错）+ 开头「环境」「数据」两段。')
    else:
        print('把整个文件发我；重点看最后 30 行和开头「环境」「数据」两段。')
    if not cmd:
        print('提示：要抓某条命令的报错，用 python tools/收集错误.py -- <命令>')


if __name__ == '__main__':
    main()
