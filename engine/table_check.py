"""
Does the small endgame table in WebAssembly give the same numbers as the full Python table?

    python engine/table_check.py [--all] [engine.wasm ...]        (needs node; about half a minute, one with --all)

Needs data/tablebase_5.npy, data/small_table_5_step2.bin and the built engines (engine/build.sh).
--all compares every 5-piece entry instead of 2.5 million random ones and the longest wins.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('MAKHOS_ROOT') or os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.abspath(os.environ.get('MAKHOS_DATA') or os.path.join(ROOT, 'data'))
NPY = os.path.join(DATA, 'tablebase_5.npy')
BIN = os.path.join(DATA, 'small_table_5_step2.bin')


def node(mode, wasm, *args):
    run = subprocess.run(['node', os.path.join(HERE, 'table_check.mjs'), mode, wasm, BIN, NPY, *map(str, args)],
                         capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def main():
    args = sys.argv[1:]
    every = '--all' in args
    engines = [os.path.abspath(a) for a in args if a != '--all']
    engines = engines or [os.path.join(HERE, 'web', f) for f in ('engine-simd.wasm', 'engine.wasm')]
    for path in [NPY, BIN, *engines]:
        if not os.path.exists(path):
            sys.exit(f'{path} is missing')
    failed = 0
    with ThreadPoolExecutor(4) as pool:  # threads that wait for node processes
        jobs = []
        for wasm in engines:
            name = os.path.basename(wasm)
            jobs += [(name, pool.submit(node, mode, wasm, *extra))
                     for mode, extra in (('few', ()), ('sample', (2_500_000,)), ('damaged', ()))]
        for name, job in jobs:
            code, text = job.result()
            failed += code != 0
            print(f'--- {name}\n{text}', end='', flush=True)
        if every:
            parts = [pool.submit(node, 'all', engines[0], p, 4) for p in range(4)]
            total = [0, 0, 0]
            for job in parts:
                code, text = job.result()
                failed += code != 0
                counts = [line.split()[1:] for line in text.splitlines() if line.startswith('COUNT')]
                if not counts:
                    print(text)
                    continue
                total = [t + int(c) for t, c in zip(total, counts[0])]
                print(''.join(line + '\n' for line in text.splitlines() if not line.startswith('COUNT')), end='')
            print(f'--- {os.path.basename(engines[0])}\n5 pieces, every entry: {total[0]:,} legal and {total[1]:,} '
                  f'impossible, {total[2]} differences')
    for wasm in engines:  # one at a time, so that the timings are not disturbed
        code, text = node('speed', wasm)
        failed += code != 0
        print(f'--- {os.path.basename(wasm)}, speed\n{text}', end='', flush=True)
    print('FAILED' if failed else 'all checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
