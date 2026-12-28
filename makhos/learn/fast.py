"""
Training games and matches with the Rust engine of the web app: the search of makhos/engine/alphabeta.py, about 3.5 times as fast.

    python -m makhos.learn.fast data --minutes 60 --nodes 40000 --workers 10 --use-net makhos/engine/weights/net_v6.npz --starts data/real_starts.npz
    python -m makhos.learn.fast match --net data/next_512.npz --against makhos/engine/weights/net_v6.npz --pairs 800 --nodes 40000

With --native the same search runs as a program (engine/src/native.rs), and with --six it knows every 6-piece position.

Needs node 22 or later, no Rust compiler, and data/small_table_5_step2.bin (makhos/engine/small_table.py). The networks
must be 512 or 1,024 wide. Only when both sides are equally wide do they need the same time per position, so that equal nodes is equal time.
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
import time

import numpy as np

from makhos.engine import alphabeta as ab
from makhos.engine.rust import BUILD, training_engine
from makhos.engine import tablebase as tb, tablebase6 as tb6
from makhos.paths import DATA, GAMES, ROOT

SCRIPT = os.path.join(ROOT, 'makhos', 'learn', 'fast.mjs')
TABLE = os.path.join(DATA, 'small_table_5_step2.bin')


def furthest(w1, b1, sign):
    """The largest sum (sign 1) or lowest (-1, as a positive number) of each neuron on any board: at most 8 pieces a side."""
    rows = np.maximum(sign * w1.reshape(4, 32, -1), 0)
    return sum(np.sort(rows[k:k + 2].max(0), axis=0)[-8:].sum(0) for k in (0, 2)) + sign * b1


def trimmed(w1, b1):
    """
    Weights whose sums always fit 16 bits. Only neurons that could overflow on some board are touched: their largest weights
    are cut a little. Such a neuron is then far beyond the 0 to 1024 that count, so the score hardly ever changes.
    """
    w1 = w1.copy()
    for sign in (1, -1):
        for j in np.flatnonzero(furthest(w1, b1, sign) >= 2 ** 15):
            most = np.maximum(sign * w1[:, j], 0).max()
            while furthest(w1[:, j:j + 1], b1[j:j + 1], sign)[0] >= 2 ** 15:
                most -= 8
                w1[:, j] = sign * np.minimum(sign * w1[:, j], most)
    return w1


def integers(net):
    """The network as the engine's file: layout as in engine/export_net.py, which only knows the network in use."""
    w1, b1, w2, b2, w3 = ab.load_net(net)
    if w1.shape not in ((128, 512), (128, 1024)):
        raise ValueError(f'{net} is {w1.shape[1]} wide; the Rust engine knows 512 and 1,024')
    # A row with a weight beyond 16 bits is halved until it fits and its output weight doubled: the same score exactly
    halved = 2.0 ** np.maximum(0, np.ceil(np.log2(np.abs(w2).max(1) / 31.99)))
    w2, b2, w3 = w2 / halved[:, None], b2 / halved, w3 * halved
    q = lambda x, bits: np.rint(np.asarray(x, np.float64) * 2 ** bits).astype(np.int64)
    parts = [q(w1, 10), q(b1, 10), q(w2, 10), q(b2, 20), q(w3, 12), q(np.load(ab.BEST_WEIGHTS), 12)]
    parts[0] = trimmed(parts[0], parts[1])
    if len(b2) not in (16, 64, 128):
        raise ValueError('the Rust engine knows 1, 4 or 8 experts')
    if (np.abs(parts[2]).sum(1) * 1024 + np.abs(parts[3])).max() >= 2 ** 31:
        raise ValueError('the network is too large for 32-bit sums')
    kinds = np.int16, np.int16, np.int16, np.int32, np.int32, np.int32
    if any(np.abs(p).max() > np.iinfo(t).max for p, t in zip(parts, kinds)):
        raise ValueError('a weight does not fit')
    w1, b1, w2, b2, w3, table = (np.ascontiguousarray(p.astype(t)) for p, t in zip(parts, kinds))
    layer = lambda k: b''.join(p[16 * k:16 * k + 16].tobytes() for p in (w2, b2, w3))
    # The first expert stands where the only one always did, the others follow at the end
    return b''.join([w1.tobytes(), b1.tobytes(), layer(0), table.tobytes(), np.ascontiguousarray(ab.ZOBRIST).tobytes(),
                     *(layer(k) for k in range(1, len(b2) // 16))])


def positions(path):
    """What a process has written: a dict of columns. place: half-moves since the start of the game; by: which of the networks thought."""
    n = np.fromfile(path + '.numbers', np.int32).reshape(-1, 8)
    return dict(boards=np.fromfile(path + '.boards', np.int8).reshape(-1, 32), scores=n[:, 0].astype(np.int16), results=n[:, 1].astype(np.int8),
                games=n[:, 2].astype(np.int64), place=n[:, 3].astype(np.uint8), move=n[:, 4].astype(np.int16), depth=n[:, 5].astype(np.int8),
                nodes=n[:, 6], by=n[:, 7].astype(np.int8))


def run(kind, nets, nodes, workers, seconds=0, pairs=0, starts=None, blunder=0.05, seed=None, native=False, six=False, look=False, save=False, node=False):
    """
    Start the processes; yields (number, folder, what it printed) as each is done.
    native: the engine as a program (makhos/engine/rust.py) instead of WebAssembly.
    six: it knows every 6-piece position; for both sides, or [for the first network, for the second]. True: from the 70 files;
    or the name of the compact file.
    save: a match also writes the positions it searched.
    look: judge the moves first, as Master does (engine/src/lib.rs); for both sides, or [for the first network, for the second].
    node: play training games of the native engine in node too; without it the program plays them alone (engine/src/games.rs), the same ones.
    """
    look = [look] * len(nets) if isinstance(look, bool) else look
    six = [six] * len(nets) if isinstance(six, (bool, str)) else six
    if native and not training_engine():
        raise ValueError('the native engine is missing or older than its source: ' + BUILD)
    if any(six) and not native:
        raise ValueError('only the native engine knows 6 pieces')
    seed = int(time.time()) * 100 if seed is None else seed
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for i, net in enumerate(nets):
            files.append(os.path.join(folder, f'{i}.bin'))
            with open(files[-1], 'wb') as f:
                f.write(integers(net))
        if starts:
            np.load(starts)['boards'].astype(np.int8).tofile(os.path.join(folder, 'starts'))
        jobs = []
        for i in range(workers):
            job = dict(kind=kind, nets=files, nodes=nodes, seconds=seconds, pairs=math.ceil(pairs / workers), blunder=blunder, table=TABLE, save=save,
                       native=native and training_engine(), table5=tb.TABLE_PATH, table6=[tb6.PATH if x is True else x or None for x in six], look=look,
                       starts=starts and os.path.join(folder, 'starts'), out=os.path.join(folder, f'out{i}'), seed=(seed + i) * 2654435761 % 2 ** 32)
            path = os.path.join(folder, f'job{i}.json')
            with open(path, 'w') as f:
                json.dump(job, f)
            command = ['node', SCRIPT, path]
            if native and kind == 'data' and not node:
                command = [job['native'], files[0], job['table5'], *[x for x in job['table6'][:1] if x], '--games=' + job['out'], f'--nodes={nodes[0]}',
                           f'--seconds={seconds}', f'--seed={job["seed"]}', f'--blunder={blunder}', *[f'--starts={job["starts"]}'] * bool(starts), *['--look'] * bool(look[0])]
            jobs.append(subprocess.Popen(command, stdout=subprocess.PIPE, text=True))
        try:
            for i, p in enumerate(jobs):
                said = p.communicate()[0]
                if p.returncode:
                    raise RuntimeError(f'worker {i} failed')
                yield seed + i, os.path.join(folder, f'out{i}'), json.loads(said)
        finally:
            for p in jobs:
                if p.poll() is None:
                    p.kill()


def data(net, nodes, workers, minutes, starts=None, out=GAMES, seed=None, **engine):
    """Play and save games in the format of `python -m makhos.learn.nnue data`; engine: native and six of `run`. Returns (games, positions)."""
    os.makedirs(out, exist_ok=True)
    games = many = 0
    for name, path, said in run('data', [net], [nodes, nodes], workers, seconds=minutes * 60, starts=starts, seed=seed, **engine):
        found = positions(path)
        del found['by']
        np.savez_compressed(os.path.join(out, f'{name}.npz'), **found)
        games, many = games + said['games'], many + said['positions']
    return games, many


def speeds(net, against, workers, **engine):
    """Nodes per second of two networks, searching the same positions in turn, with as many processes as the match will have."""
    return np.mean([said['speeds'] for _, _, said in run('speed', [net, against], [40000, 40000], workers, **engine)], 0)


def match(net, against, nodes, workers, pairs, starts=None, seed=None, save=None, special=(False, False), **engine):
    """Scores of `net`, two games in a row from the same start. nodes: for both, or [for net, for against]. engine: native and six of `run`.
    save: a folder for the positions both sides thought about, with the name of the network in `nets[by]`. special: which of the two is a weak
    or an unusual player; its scores are marked, so that training can leave them out (`by_special`)."""
    nodes = [nodes, nodes] if isinstance(nodes, int) else nodes
    scores = []
    for name, path, said in run('match', [net, against], nodes, workers, pairs=pairs, starts=starts, seed=seed, save=bool(save), **engine):
        scores.append(said['scores'])
        if save:
            os.makedirs(save, exist_ok=True)
            found = positions(path)
            np.savez_compressed(os.path.join(save, f'match_{name}.npz'), **found, by_special=np.array(special)[found['by']],
                                nets=[os.path.basename(net), os.path.basename(against)])
    return np.concatenate(scores)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['data', 'match'])
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--nodes', type=int, default=40000)
    ap.add_argument('--pairs', type=int, default=800)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--use-net', default=ab.BEST_NET)
    ap.add_argument('--net')
    ap.add_argument('--against', default=ab.BEST_NET)
    ap.add_argument('--starts')
    ap.add_argument('--equal-time', action='store_true', help='match: --nodes for the opponent, and as many for the network as it manages in that time')
    ap.add_argument('--save', metavar='FOLDER', help='match: keep the positions both sides thought about, with their scores')
    ap.add_argument('--special', choices=['net', 'against', 'both'], help='with --save: this player is weak or unusual; its scores are marked')
    ap.add_argument('--native', action='store_true', help='the engine as a program, about a third faster: ' + BUILD)
    ap.add_argument('--six', choices=['both', 'net'], help='with --native: every 6-piece position is known to all, or in a match only to --net')
    ap.add_argument('--look', choices=['both', 'net'], help='judge the moves first, as Master does: all, or in a match only --net')
    a = ap.parse_args()
    engine = dict(native=a.native, look=a.look == 'both' or (a.look == 'net' and a.step == 'match' and [True, False]), six=a.six == 'both' or (a.six == 'net' and a.step == 'match' and [True, False]))
    if a.step == 'data':
        print('{:,} games, {:,} positions'.format(*data(a.use_net, a.nodes, a.workers, a.minutes, a.starts, **engine)))
    else:
        nodes = [a.nodes, a.nodes]
        if a.equal_time:
            mine, theirs = speeds(a.net, a.against, a.workers, **engine)
            nodes[0] = int(a.nodes * mine / theirs)
            print(f'{mine:,.0f} and {theirs:,.0f} nodes/s')
        s = match(a.net, a.against, nodes, a.workers, a.pairs, a.starts, save=a.save, special=(a.special in ('net', 'both'), a.special in ('against', 'both')), **engine)
        margin = 1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / math.sqrt(len(s) / 2)
        print(f'{nodes[0]} against {nodes[1]} nodes: +{(s == 1).sum()} ={(s == .5).sum()} -{(s == 0).sum()} | score {s.mean():.1%} ± {margin:.1%}')
