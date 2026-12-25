// The solutions are in puzzles.json, so everything here happens in the browser (makhos/play/make_puzzles.py)
const $ = id => document.getElementById(id);
const REPLY_MS = 700;

let puzzles = [], index = 0, node = null, shown = '', path = [], last = [], hinted = null, timer = null, helped = false;

const at = (r, c) => r * 4 + (c >> 1);
const same = (a, b) => a.every((p, i) => p[0] === b[i][0] && p[1] === b[i][1]);
const fits = m => m.path.length > path.length && same(path, m.path);

// Solved puzzles are remembered on this device only
function solved() {
    try { return new Set(JSON.parse(localStorage.getItem('makhos_solved')) || []); } catch (e) { return new Set(); }
}
function remember(board) {
    try { localStorage.setItem('makhos_solved', JSON.stringify([...solved().add(board)])); } catch (e) { /* private window */ }
}

function say(text, comment = '', over = false) {
    $('turn-indicator').textContent = text;
    $('turn-indicator').className = over ? 'game-over' : '';
    $('ai-comment').textContent = comment;
}

function draw() {
    const el = $('board');
    el.innerHTML = '';
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const square = document.createElement('div');
        const dark = (r + c) % 2 === 1, v = dark ? shown[at(r, c)] : '.';
        const on = list => list.some(p => p[0] === r && p[1] === c);
        square.className = `square ${dark ? 'dark' : 'light'}`;
        if (on(last)) square.classList.add('last-move');
        if (on(path)) square.classList.add('selected');
        if (v !== '.') {
            const piece = document.createElement('div');
            piece.className = `piece ${v.toLowerCase() === 'o' ? 'p1' : 'p2'}${v === v.toUpperCase() ? ' king' : ''}`;
            if (node && node.moves.some(m => same([[r, c]], m.path))) piece.classList.add('interactive');
            square.appendChild(piece);
        }
        if (hinted && hinted[0] === r && hinted[1] === c) square.classList.add('hint');
        if (node && path.length && node.moves.some(m => fits(m) && same([[r, c]], [m.path[path.length]]))) {
            square.classList.add('hint');
            square.onclick = () => step(r, c);
        } else if (node && path.length < 2 && v.toLowerCase() === 'o') {
            square.onclick = () => { path = [[r, c]]; hinted = null; draw(); };
        }
        el.appendChild(square);
    }
}

function step(r, c) {
    path.push([r, c]);
    const move = node.moves.find(m => m.path.length === path.length && same(path, m.path));
    if (!move) return draw();
    path = [];
    if (!move.right) {
        say(move.wins ? 'That wins too, but there is a prettier way.' : 'Not that one. Try again.');
        return draw();
    }
    play(move);
}

function play(move, then) {
    const following = move.next;
    node = null;
    shown = move.after;
    last = move.path;
    hinted = null;
    say(move.path.length > 2 ? 'ปัง '.repeat(move.path.length - 2) + 'ปั้ง!' : 'Good!');
    draw();
    timer = setTimeout(() => {
        if (move.reply) { shown = move.reply.after; last = move.reply.path; }
        node = following || null;
        if (node) say('Your move (red)');
        else finish();
        draw();
        if (node && then) timer = setTimeout(then, REPLY_MS);
    }, REPLY_MS);
}

function finish() {
    if (helped) return say('That is how it is done.', 'The rest is a certain win.', true);
    remember(puzzles[index].start.board);
    list();
    say('Solved! 🎉', 'The rest is a certain win.', true);
}

function open(i) {
    clearTimeout(timer);
    index = (i + puzzles.length) % puzzles.length;
    const p = puzzles[index];
    node = p.start; shown = node.board; path = []; last = []; hinted = null; helped = false;
    $('puzzle').value = index;
    const side = p.edge < 0 ? `You are ${-p.edge} behind (a king counts as 3).` : 'Material is level.';
    $('about').textContent = `Give away ${p.given} pieces and win. ${side}`;
    say('Your move (red)');
    draw();
}

function list() {
    const done = solved();
    $('puzzle').innerHTML = '';
    puzzles.forEach((p, i) => $('puzzle').add(new Option(`${done.has(p.start.board) ? '✓ ' : ''}${i + 1}. Give ${p.given}`, i)));
    $('puzzle').value = index;
}

const right = () => node && node.moves.find(m => m.right);

function solution() {
    if (!node) return;
    helped = true;
    path = [];
    play(right(), solution);
}

$('puzzle').onchange = () => open(Number($('puzzle').value));
$('next').onclick = () => open(index + 1);
$('again').onclick = () => open(index);
$('hint').onclick = () => { if (node) { path = []; hinted = right().path[0]; say('Move this piece.'); draw(); } };
$('solution').onclick = () => { clearTimeout(timer); if (!node) open(index); solution(); };

fetch('puzzles.json').then(r => r.json()).then(data => {
    puzzles = data;
    list();
    const done = solved(), first = puzzles.findIndex(p => !done.has(p.start.board));
    open(Math.max(first, 0));
}).catch(() => say('The puzzles could not be loaded.'));
