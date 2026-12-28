import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from makhos.engine import alphabeta as ab
from makhos.learn import nnue
from makhos.learn.fast import furthest, integers

PUBLIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine', 'web')
SCRIPT = """
import { readFileSync } from 'node:fs';
const [folder, net, boards] = process.argv.slice(1);
const { load } = await import('file:///' + folder.replaceAll('\\\\', '/') + '/engine.js');
const all = new Int8Array(readFileSync(boards).buffer.slice(0)), said = [];
for (const wasm of ['engine-simd.wasm', 'engine.wasm']) {
    const e = await load(readFileSync(folder + '/' + wasm), readFileSync(net));
    said.push(Array.from({ length: all.length / 32 }, (_, i) => e.evaluate(all.subarray(i * 32, i * 32 + 32))));
}
console.log(JSON.stringify(said));
"""


def boards(n=400, seed=3):
    rng, out = np.random.default_rng(seed), np.zeros((n, 32), np.int8)
    for i, b in enumerate(out):
        pieces, kings = 2 + i % 15, i % 2
        b[rng.choice(32, pieces, replace=False)] = rng.choice([1, -1], pieces) * (rng.integers(1, 3, pieces) if kings else 1)
    return out


def network(experts, path, width=512):
    """The network in use with other output layers for every expert. 1,024 wide: every neuron twice, sharing its output weights."""
    with np.load(ab.BEST_NET) as d:
        net = dict(d)
    if width == 1024:
        share = np.random.default_rng(1).uniform(0.3, 0.7, (512, 1))
        net.update(w1=np.tile(net['w1'], 2), b1=np.tile(net['b1'], 2), w2=np.concatenate([net['w2'] * share, net['w2'] * (1 - share)]))
    rng = np.random.default_rng(experts)
    net['w2'] = np.concatenate([net['w2'] * rng.uniform(0.5, 1) for _ in range(experts)], 1).astype(np.float32)
    net['b2'], net['w3'] = (np.concatenate([net[k] * rng.uniform(0.5, 1) for _ in range(experts)]).astype(np.float32) for k in ('b2', 'w3'))
    np.savez(path, **net)
    return str(path)


@pytest.mark.parametrize('experts, width', [(1, 512), (4, 512), (8, 512), (1, 1024), (8, 1024)])
def test_every_way_to_compute_it_agrees(tmp_path, experts, width):
    torch = pytest.importorskip('torch')
    path, b = network(experts, tmp_path / 'net.npz', width), boards()
    net, weights = ab.load_net(path), ab.AlphaBeta().weights
    python = [ab.evaluate(x, weights, net) for x in b]
    # the formula used in training
    a = net[1] + np.stack([sum(net[0][(p - 1 if p > 0 else 1 - p) * 32 + i] for i, p in enumerate(x) if p) for x in b])
    each = np.maximum(a.clip(0, 1) @ net[2].T + net[3], 0) * net[4]
    extra = nnue.judged(torch.from_numpy(each), torch.from_numpy(nnue.groups(b))).numpy()
    assert np.abs(python - (nnue._table_scores(b, weights) + 100 * extra)).max() <= 1.01
    if not shutil.which('node'):
        return
    (tmp_path / 'net.bin').write_bytes(integers(path))
    b.tofile(tmp_path / 'boards')
    said = subprocess.run(['node', '--input-type=module', '-e', SCRIPT, PUBLIC, str(tmp_path / 'net.bin'), str(tmp_path / 'boards')],
                          capture_output=True, text=True, check=True).stdout
    simd, plain = json.loads(said)
    assert simd == plain
    assert np.abs(np.array(simd) - python).max() <= 3  # integers round


KEPT = """
import { readFileSync } from 'node:fs';
const [folder, net, boards] = process.argv.slice(1);
const { load } = await import('file:///' + folder.replaceAll('\\\\', '/') + '/engine.js');
const all = new Int8Array(readFileSync(boards)), said = [], file = readFileSync(net);
const every = Array.from({ length: all.length / 32 }, (_, i) => all.subarray(i * 32, i * 32 + 32));
for (const name of ['engine-simd.wasm', 'engine.wasm']) {
    const wasm = readFileSync(folder + '/' + name), used = await load(wasm, file);
    for (const fresh of [false, true]) {
        const answers = [];
        for (const board of every) {
            const e = fresh ? await load(wasm, file) : used;
            e.reset();
            const r = e.search(board, { nodes: 1500 });
            answers.push([r.action, r.score, r.depth, r.nodes, ...r.after]);
        }
        said.push(answers);
    }
}
let refused = 0;
for (const length of [file.length - 1, file.length + 2, 3e6]) await load(readFileSync(folder + '/engine.wasm'), new Uint8Array(length)).catch(() => refused++);
console.log(JSON.stringify([refused, said]));
"""


@pytest.mark.skipif(not shutil.which('node'), reason='needs node')
@pytest.mark.parametrize('experts, width', [(1, 512), (8, 1024)])
def test_what_the_engine_keeps_changes_nothing(tmp_path, experts, width):
    """Sums and scores of earlier positions are used again: a new engine must find the same, with and without SIMD."""
    (tmp_path / 'net.bin').write_bytes(integers(network(experts, tmp_path / 'net.npz', width)))
    boards(60).tofile(tmp_path / 'boards')
    said = subprocess.run(['node', '--input-type=module', '-e', KEPT, PUBLIC, str(tmp_path / 'net.bin'), str(tmp_path / 'boards')],
                          capture_output=True, text=True, check=True).stdout
    refused, (first, *others) = json.loads(said)
    assert refused == 3 and all(o == first for o in others)
    assert np.mean([a[2] > 2 for a in first]) > 0.5  # real searches


def test_only_widths_the_engine_knows(tmp_path):
    with np.load(ab.BEST_NET) as d:
        net = dict(d, w1=d['w1'][:, :256], b1=d['b1'][:256], w2=d['w2'][:256])
    np.savez(tmp_path / 'net.npz', **net)
    with pytest.raises(ValueError, match='256 wide'):
        integers(str(tmp_path / 'net.npz'))


def test_a_wide_network_that_could_overflow_is_refused_or_cut(tmp_path):
    path = network(1, tmp_path / 'net.npz', 1024)
    with np.load(path) as d:
        net = dict(d)
    np.savez(tmp_path / 'large.npz', **dict(net, w2=np.full_like(net['w2'], 2.0)))  # 1,024 neurons x 2 x 2^20 is 2^31
    with pytest.raises(ValueError, match='32-bit'):
        integers(str(tmp_path / 'large.npz'))
    w1 = net['w1'].copy()
    w1[:, 1000] = 3.0  # 16 pieces would reach 49,152 in 16 bits
    np.savez(tmp_path / 'steep.npz', **dict(net, w1=w1))
    raw = np.frombuffer(integers(str(tmp_path / 'steep.npz')), np.int16, 129 * 1024).reshape(129, 1024).astype(np.int64)
    assert max(furthest(raw[:128], raw[128], sign).max() for sign in (1, -1)) < 2 ** 15


def test_groups_are_the_experts():
    for b, g in zip(boards(), nnue.groups(boards())):
        pieces, king = np.count_nonzero(b), bool((abs(b) == 2).any())
        assert g == ab.expert_of(pieces, king, 8) and g % 4 == ab.expert_of(pieces, king, 4) and ab.expert_of(pieces, king, 1) == 0


def test_experts_start_equal_and_learn_their_phase():
    torch = pytest.importorskip('torch')
    b = boards(600)
    kinds = np.select([b == 1, b == 2, b == -1, b == -2], [0, 1, 2, 3], -1)
    idx = torch.from_numpy(np.sort(np.where(kinds >= 0, kinds * 32 + np.arange(32), 128), 1)[:, :16].astype(np.int64))
    group, rows = torch.from_numpy(nnue.groups(b)), torch.arange(600)
    target = torch.where(group % 4 == 3, 0.9, 0.1)  # what is true with many pieces is false with few
    seen = []

    def held_out(logits):
        with torch.no_grad():
            seen.append(logits(rows))
        return 0.0, 0.0, 0.0
    _, net = nnue._fit_once(32, 20, 100, rows, idx, torch.zeros(600), target, held_out, lambda *a: None, 8, group)
    assert net['w2'].shape == (32, 128) and len(net['b2']) == len(net['w3']) == 128
    assert seen[-1][group % 4 == 3].mean() > 0.5 and seen[-1][group % 4 != 3].mean() < -0.5


def test_a_weight_beyond_16_bits_changes_no_score(tmp_path):
    """Two equal networks: in one, a row is 40 times as large and its output weight 40 times smaller."""
    if not shutil.which('node'):
        pytest.skip('needs node')
    path, said = network(8, tmp_path / 'net.npz'), []
    with np.load(path) as d:
        net = dict(d)
    row = int(np.abs(net['w2']).max(0).argmax())
    boards(600).tofile(tmp_path / 'boards')
    for times in (1, 40):
        other = {**net, 'w2': net['w2'].copy(), 'b2': net['b2'].copy(), 'w3': net['w3'].copy()}
        other['w2'][:, row] *= times
        other['b2'][row] *= times
        other['w3'][row] /= times
        assert times == 1 or np.abs(other['w2']).max() > 32
        np.savez(tmp_path / 'other.npz', **other)
        (tmp_path / 'net.bin').write_bytes(integers(str(tmp_path / 'other.npz')))
        out = subprocess.run(['node', '--input-type=module', '-e', SCRIPT, PUBLIC, str(tmp_path / 'net.bin'), str(tmp_path / 'boards')],
                             capture_output=True, text=True, check=True).stdout
        said.append(np.array(json.loads(out)[0]))
    assert np.abs(said[0] - said[1]).max() <= 2  # the integers round differently
