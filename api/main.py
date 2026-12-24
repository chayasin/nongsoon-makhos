"""
Web server for playing against the AI: the page and its API on one address, one game per visitor.

    python -m uvicorn api.main:app --port 8000

Run a single uvicorn worker: games are kept in this process's memory.
"""
import glob
import logging
import os
import random
import re
import sys
from contextlib import asynccontextmanager
from typing import Annotated, List, Literal, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from api import search
from api.games import Full, Game, Games, address_of
from api.limits import Limits
from play.styles import DEFAULT_NODES, STYLES

COOKIE = 'makhos_game'
COOKIE_SECONDS = 24 * 60 * 60
MAX_NODES = 500_000  # the web page's Expert level
MAX_SIMULATIONS = 400
WEB_TYPES = ('.html', '.js', '.json', '.css', '.svg', '.png', '.ico')

log = logging.getLogger('uvicorn.error')
games = Games()


@asynccontextmanager
async def lifespan(app):
    app.state.searcher = search.Searcher()
    app.state.styles_ready = await app.state.searcher.warm_up()
    yield
    app.state.searcher.close()


# The page needs no API documentation, and the generated one loads scripts from another site
app = FastAPI(lifespan=lifespan, openapi_url=None)
app.add_middleware(Limits)


@app.exception_handler(RequestValidationError)
def bad_request(request, error):
    # The default answer repeats the input, and fails on values such as NaN
    fields = sorted({str(e['loc'][1]) for e in error.errors() if len(e['loc']) > 1 and e['type'] != 'json_invalid'})
    return JSONResponse({'detail': 'Invalid request' + (f": {', '.join(fields)}"[:200] if fields else '')}, 422)


class MoveRequest(BaseModel):
    move: List[Tuple[int, int]] = Field(min_length=2, max_length=20)


class AIMoveRequest(BaseModel):
    model_name: str = Field("Random", max_length=100)
    num_simulations: int = Field(200, ge=0, le=MAX_SIMULATIONS)
    temperature: float = Field(0.0, ge=0, le=5, allow_inf_nan=False)
    c_puct: float = Field(1.5, ge=0, le=20, allow_inf_nan=False)
    # Play style. Without it the network plays. With it the deep engine plays, nodes is the difficulty and the
    # settings above are ignored, except that Explorer asks the network what is usual.
    style: Optional[Literal[tuple(STYLES)]] = None
    nodes: int = Field(DEFAULT_NODES, ge=1, le=MAX_NODES)
    # Side the AI should play for. If it is not that side's turn, nothing is played.
    player: Optional[Literal[1, -1]] = None


def set_cookie(request, response, key):
    response.set_cookie(COOKIE, key, max_age=COOKIE_SECONDS, httponly=True, samesite='lax',
                        secure=request.url.scheme == 'https')


def new_game(request, response):
    try:
        key, game = games.create(address_of(request))
    except Full:
        raise HTTPException(503, "Too many games are running. Please try again later.", {'Retry-After': '60'})
    set_cookie(request, response, key)
    return game


async def current_game(request: Request) -> Game:
    game = games.get(request.cookies.get(COOKIE, ''))
    if game is None:
        raise HTTPException(404, "No game found. It may have ended because nobody played for a while.")
    return game


CurrentGame = Annotated[Game, Depends(current_game)]


def describe(game):
    is_over, winner = game.state.is_game_over()
    return {
        "board": game.state.board,
        "current_player": game.state.current_player,
        "is_game_over": is_over,
        "winner": winner,
        "legal_moves": [] if is_over else game.state.get_legal_moves(),
        "last_move": game.last_move,
    }


@app.get("/state")
async def get_state(request: Request, response: Response):
    """The visitor's game; a first visit starts one."""
    return describe(games.get(request.cookies.get(COOKIE, '')) or new_game(request, response))


@app.api_route("/reset", methods=["GET", "POST"])
async def reset_game(request: Request, response: Response):
    key = request.cookies.get(COOKIE, '')
    game = games.get(key)
    if game is None:
        game = new_game(request, response)
    else:
        game.restart()
        set_cookie(request, response, key)
    return describe(game)


@app.get("/models")
def get_models():
    names = [os.path.basename(f) for kind in ('iter', 'cloned')
             for f in glob.glob(os.path.join(ROOT, 'models', f'makhos_{kind}_*.pt'))]

    def iteration(name):
        m = re.search(r'iter_(\d+)', name)
        return int(m.group(1)) if m else -1
    return ["Random"] + sorted(names, key=iteration)


@app.get("/styles")
async def get_styles():
    return [{"name": s.name, "description": s.description} for s in STYLES.values()]


@app.post("/move")
async def make_move(req: MoveRequest, game: CurrentGame):
    if game.state.is_game_over()[0]:
        raise HTTPException(409, "The game is over")
    if game.searching:
        raise HTTPException(409, "The AI is thinking about this game")
    if req.move not in game.state.get_legal_moves():
        raise HTTPException(400, "Illegal move")
    game.play(req.move)
    return describe(game)


@app.post("/ai-move")
async def make_ai_move(req: AIMoveRequest, request: Request, game: CurrentGame):
    if game.state.is_game_over()[0]:
        return describe(game)
    if req.player not in (None, game.state.current_player):
        raise HTTPException(409, "It is not the AI's turn")
    if game.searching:
        raise HTTPException(409, "The AI is already thinking about this game")
    models = get_models()
    # The name becomes part of a path, so only names from our own list are accepted
    if req.model_name not in models:
        raise HTTPException(422, "Unknown model")

    if req.style:
        if not app.state.styles_ready:
            raise HTTPException(503, "Play styles need the endgame table: python -m engine.tablebase")
        name = req.model_name if req.model_name != "Random" else models[-1]
        work = (search.style_move, req.style, req.nodes, name if name != "Random" else None,
                game.past + [game.state] if req.style == 'rival' else None)
    elif req.model_name == "Random":
        game.play(random.choice(game.state.get_legal_moves()))
        return describe(game)
    else:
        work = (search.network_move, req.model_name, req.num_simulations, req.c_puct, req.temperature)

    before = game.state
    function, *settings = work
    game.searching = True
    try:
        result = await app.state.searcher.run(address_of(request), function, before, *settings)
    except search.Busy:
        raise HTTPException(503, "Many people are playing right now. Please wait a moment.", {'Retry-After': '2'})
    except Exception:
        log.exception("AI move failed")
        raise HTTPException(500, "The AI could not find a move because of a server error")
    finally:
        game.searching = False
    if game.state is not before:
        raise HTTPException(409, "The game was restarted while the AI was thinking")
    move, summary = result if req.style else (result, None)
    game.play(move)
    return {**describe(game), "ai": summary} if summary else describe(game)


# Only these exact names are served, so no request can lead to another file. New files need a restart.
WEB_DIR = os.path.join(ROOT, 'webapp')
WEB_FILES = {name: os.path.join(WEB_DIR, name) for name in os.listdir(WEB_DIR) if name.endswith(WEB_TYPES)}


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/{name}", methods=["GET", "HEAD"])
async def web_file(name: str = 'index.html'):
    if name not in WEB_FILES:
        raise HTTPException(404, "Not found")
    return FileResponse(WEB_FILES[name])
