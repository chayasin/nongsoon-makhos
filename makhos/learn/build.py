"""
Build the engine as a program with profile-guided optimisation: the compiler sees which ways training games really take.

    python -m makhos.learn.build               for any PC: AVX-512, AVX2 or neither is chosen when the program starts
    python -m makhos.learn.build --training    for the processor of this PC only, in a file of its own that only training games use (makhos/learn/fast.py)

Same moves, scores and counts as the plain build (docs/lab-notes/56-the-same-moves-faster.md). Takes a few minutes, one thread.
Needs llvm-profdata, a part of Rust's own tools: rustup component add llvm-tools
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile

from makhos.engine import rust, tablebase as tb
from makhos.engine.alphabeta import BEST_NET
from makhos.learn.fast import integers

# Positions a search, seconds, seed, judge the moves first
GAMES = (5000, 20, 11, False), (50000, 20, 12, False), (50000, 10, 13, True)


def cargo(target, flags):
    subprocess.run(['cargo', 'build', '-j', '1', '--release', '--features', 'native', '--bin', 'makhos', '--target-dir', target],
                   cwd=rust.SOURCE, env={**os.environ, 'RUSTFLAGS': ' '.join(flags)}, check=True)
    return os.path.join(target, 'release', os.path.basename(rust.PROGRAM))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--training', action='store_true', help='only for the processor of this PC')
    ap.add_argument('--nets', nargs='+', default=[BEST_NET], help='networks that play the games: best one of each width in use')
    a = ap.parse_args()
    if shutil.which('cargo') is None:
        os.environ['PATH'] += os.pathsep + os.path.expanduser('~/.cargo/bin')
    root = subprocess.run(['rustc', '--print', 'sysroot'], capture_output=True, text=True, check=True).stdout.strip()
    merge = glob.glob(os.path.join(root, 'lib', 'rustlib', '*', 'bin', 'llvm-profdata*'))
    if not merge:
        raise SystemExit('llvm-profdata is missing: rustup component add llvm-tools')
    flags = ['-Ctarget-cpu=native'] if a.training else []
    six = rust.six_pieces() or (rust.COMPACT if os.path.exists(rust.COMPACT) else None)
    with tempfile.TemporaryDirectory() as folder:
        if ' ' in folder:
            raise SystemExit('RUSTFLAGS allows no space in the folder for temporary files: ' + folder)
        seen = os.path.join(folder, 'seen')
        program = cargo(os.path.join(folder, 'target'), flags + ['-Cprofile-generate=' + seen])
        for net in a.nets:
            file = os.path.join(folder, 'net.bin')
            with open(file, 'wb') as f:
                f.write(integers(net))
            for nodes, seconds, seed, look in GAMES:
                print(net, nodes, flush=True)
                subprocess.run([program, file, tb.TABLE_PATH, *[six] * bool(six), '--games=' + os.path.join(folder, 'games'), f'--nodes={nodes}',
                                f'--seconds={seconds}', f'--seed={seed}', *['--look'] * look], check=True)
        merged = os.path.join(folder, 'merged')
        subprocess.run([merge[0], 'merge', '-o', merged, seen], check=True)
        built = cargo(os.path.join(folder, 'best'), flags + ['-Cprofile-use=' + merged])
        goal = rust.TRAINING if a.training else rust.PROGRAM
        os.makedirs(os.path.dirname(goal), exist_ok=True)
        shutil.copy(built, goal)
        print(goal)


if __name__ == '__main__':
    main()
