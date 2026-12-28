"""The web server: separate games, limits, bad input, and nothing but the web files served."""
import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient

from makhos.web import games as games_module
from makhos.web import search
from makhos.web.games import Full, Games
from makhos.web.server import MAX_NODES, app, games
from makhos.engine import tablebase as tb
from makhos.engine.rules import MakhosState

needs_table = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason="tablebase not built")


@pytest.fixture(scope='module')
def server():
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture
def visitor(server):
    """Makes visitors with a cookie jar each."""
    games.games.clear()
    return lambda: TestClient(app, raise_server_exceptions=False)


def test_visitors_have_their_own_game(visitor):
    a, b = visitor(), visitor()
    start = a.get('/state').json()
    assert b.get('/state').json() == start
    moved = a.post('/move', json={'move': start['legal_moves'][0]}).json()
    assert moved['current_player'] == -1 and moved['last_move'] == start['legal_moves'][0]
    assert a.get('/state').json() == moved and b.get('/state').json() == start
    replied = a.post('/ai-move', json={'player': -1}).json()  # Random
    assert replied['current_player'] == 1 and b.get('/state').json() == start
    assert a.post('/reset').json() == start
    assert len(games.games) == 2


@needs_table
def test_ai_plays_only_for_the_side_asked(visitor):
    a = visitor()
    start = a.get('/state').json()
    ask = {'style': 'master', 'nodes': 1000, 'player': -1}
    assert a.post('/ai-move', json=ask).status_code == 409
    a.post('/move', json={'move': start['legal_moves'][0]})
    answer = a.post('/ai-move', json=ask).json()
    assert answer['ai']['style'] == 'master' and answer['current_player'] == 1


def test_what_trickster_showed_outlives_the_game(visitor, monkeypatch):
    a, asked = visitor(), []

    async def run(address, function, state, style, nodes, model, past, shown):
        asked.append((style, past and len(past)))
        shown.now, shown.cool = shown.now + ['line'], True
        return state.get_legal_moves()[0], {'style': style, 'reason': 'shot'}, shown
    monkeypatch.setattr(app.state.searcher, 'run', run)
    monkeypatch.setattr(app.state, 'styles_ready', True)
    a.get('/state')
    for style in ('trickster', 'master', 'trickster'):
        a.post('/ai-move', json={'style': style, 'nodes': 1000})
    assert asked == [('trickster', 1), ('master', None), ('trickster', 3)]
    a.post('/reset')
    a.post('/ai-move', json={'style': 'trickster', 'nodes': 1000})
    shown = games.get(a.cookies['makhos_game']).shown
    assert shown.games == 1 and shown.last == {'line': 1} and shown.now == ['line']


def test_cookie(visitor):
    a = visitor()
    cookie = a.get('/state').headers['set-cookie'].lower()
    assert 'httponly' in cookie and 'samesite=lax' in cookie and 'secure' not in cookie
    assert 'set-cookie' not in a.get('/state').headers
    # a key made up by the visitor is never used
    b = visitor()
    b.cookies.set('makhos_game', 'chosen')
    b.get('/state')
    assert 'chosen' not in games.games


def test_no_game(visitor):
    a = visitor()
    assert a.post('/move', json={'move': [[6, 1], [5, 0]]}).status_code == 404
    assert a.post('/ai-move', json={}).status_code == 404
    assert not games.games


def test_finished_game(visitor):
    a = visitor()
    a.get('/state')
    game, = games.games.values()
    game.state.moves_without_capture = 50
    state = a.get('/state').json()
    assert state['is_game_over'] and state['winner'] == 0 and state['legal_moves'] == []
    assert a.post('/move', json={'move': [[6, 1], [5, 0]]}).status_code == 409
    assert a.post('/ai-move', json={}).json() == state


def test_store_limits(monkeypatch):
    store = Games()
    monkeypatch.setattr(games_module, 'MAX_GAMES', 3)
    monkeypatch.setattr(games_module, 'MAX_GAMES_PER_ADDRESS', 2)
    (first, _), (second, _), (other, _) = store.create('a'), store.create('a'), store.create('b')
    store.games[second].used -= 10
    third, _ = store.create('a')  # replaces the one of the same address that was idle longest
    assert set(store.games) == {first, third, other}
    with pytest.raises(Full):
        store.create('c')
    store.games[other].used -= games_module.IDLE_SECONDS + 1
    assert store.get(other) is None
    store.create('c')


@pytest.mark.parametrize('path,body', [
    ('/move', {'move': [[6, 1], [3, 3]]}), ('/move', {'move': []}), ('/move', {'move': [[6, 1]] * 21}),
    ('/move', {'move': 'x'}), ('/move', {}), ('/move', []), ('/move', {'move': [[6, 1], [10 ** 30, 0]]}),
    ('/ai-move', {'nodes': MAX_NODES + 1, 'style': 'master'}), ('/ai-move', {'num_simulations': 10 ** 9}),
    ('/ai-move', {'model_name': '../data/tablebase_4.npy'}), ('/ai-move', {'model_name': '../.env'}),
    ('/ai-move', {'model_name': 'replay_buffer.pkl'}), ('/ai-move', {'style': 'nobody'}), ('/ai-move', {'player': 0}),
])
def test_bad_input(visitor, path, body):
    a = visitor()
    start = a.get('/state').json()
    assert a.post(path, json=body).status_code in (400, 422)
    assert a.get('/state').json() == start


@pytest.mark.parametrize('body,status', [
    (b'{', 422), (b'\xff', 400), (b'[' * 4000, 400), (b'{"temperature": NaN}', 422), (b'{"c_puct": Infinity}', 422),
    (b' ' * 5000, 413),
])
def test_bad_bodies(visitor, body, status):
    a = visitor()
    a.get('/state')
    r = a.post('/ai-move', content=body, headers={'content-type': 'application/json'})
    assert r.status_code == status and 'detail' in r.json()


def test_web_files(visitor):
    a = visitor()
    page = a.get('/')
    assert page.status_code == 200 and 'not a person' in page.text
    assert "default-src 'self'" in page.headers['content-security-policy']
    for name in ('app.js', 'style.css', 'index.html'):
        assert a.get('/' + name).status_code == 200


@pytest.mark.parametrize('path', [
    '/.env', '/../.env', '/%2e%2e/.env', '/..%2f.env', '/..%5c.env', '/static/../.env', '/makhos/web/server.py', '/server.py',
    '/data/tablebase_4.npy', '/C:/Windows/win.ini', '/C:%5cWindows%5cwin.ini', '//127.0.0.1/c$/x', '/index.html::$DATA',
    '/index.html%00', '/static', '/docs', '/openapi.json', '/CON', '/README.md', '/.git/config',
])
def test_other_files_are_not_served(visitor, path):
    assert visitor().get(path).status_code == 404


def test_queue_limits(server, monkeypatch):
    searcher = app.state.searcher
    monkeypatch.setattr(search, 'MAX_WAITING', 3)
    monkeypatch.setattr(search, 'MAX_WAITING_PER_ADDRESS', 2)

    async def scenario():
        order = []

        async def ask(address, name):
            await searcher.run(address, time.sleep, 0.05)
            order.append(name)
        tasks = [asyncio.create_task(ask(a, n)) for a, n in (('a', 1), ('a', 2))]
        await asyncio.sleep(0)
        with pytest.raises(search.Busy):
            await searcher.run('a', time.sleep, 0)
        tasks.append(asyncio.create_task(ask('b', 3)))
        await asyncio.sleep(0)
        with pytest.raises(search.Busy):
            await searcher.run('c', time.sleep, 0)
        await asyncio.gather(*tasks)
        return order
    assert asyncio.run(scenario()) == [1, 2, 3]
    assert not searcher.waiting


@needs_table
def test_search_process_is_replaced_after_a_crash(server):
    async def crash():
        await app.state.searcher.run('a', os._exit, 1)
    with pytest.raises(search.Crashed):
        asyncio.run(crash())

    async def recover():
        return await app.state.searcher.run('a', search.style_move, MakhosState(), 'master', 1000, None)
    move, summary, *_ = asyncio.run(recover())
    assert move in MakhosState().get_legal_moves() and summary['style'] == 'master'
