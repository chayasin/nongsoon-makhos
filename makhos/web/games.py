"""One game per visitor, kept in memory. Only the event loop touches these, so no locks are needed."""
import ipaddress
import secrets
import time
from dataclasses import dataclass, field
from typing import Optional

from makhos.engine.rules import MakhosState
from makhos.play.shown import Shown

MAX_GAMES = 500
MAX_GAMES_PER_ADDRESS = 30  # many people can share one address on a mobile network or at a school
PAST = 24  # half-moves kept
IDLE_SECONDS = 2 * 60 * 60


@dataclass
class Game:
    address: str
    state: MakhosState = field(default_factory=MakhosState)
    last_move: Optional[list] = None
    used: float = field(default_factory=time.monotonic)
    searching: bool = False
    past: list = field(default_factory=list)  # the latest positions before `state`, for Rival and Trickster
    shown: Shown = field(default_factory=Shown)  # Trickster's cool moves in this visitor's games

    def restart(self):
        if self.past:
            self.shown.over()
        self.state = MakhosState()
        self.last_move = None
        self.past = []

    def play(self, move):
        self.past = self.past[-PAST:] + [self.state.clone()]
        self.state.make_move(move)
        self.last_move = move


class Full(Exception):
    """No room for another game."""


class Games:
    def __init__(self):
        self.games = {}

    def get(self, key):
        """The visitor's game, or None if it never existed or was idle too long."""
        game = self.games.get(key)
        if game is None:
            return None
        if self._expired(game):
            del self.games[key]
            return None
        game.used = time.monotonic()
        return game

    def create(self, address):
        """(key, game). An address with too many games loses its own oldest one, never somebody else's."""
        for key in [k for k, g in self.games.items() if self._expired(g)]:
            del self.games[key]
        own = [k for k, g in self.games.items() if g.address == address]
        if len(own) >= MAX_GAMES_PER_ADDRESS:
            idle = [k for k in own if not self.games[k].searching]
            if not idle:
                raise Full
            del self.games[min(idle, key=lambda k: self.games[k].used)]
        elif len(self.games) >= MAX_GAMES:
            raise Full
        key = secrets.token_urlsafe(24)
        self.games[key] = Game(address)
        return key, self.games[key]

    @staticmethod
    def _expired(game):
        return not game.searching and time.monotonic() - game.used > IDLE_SECONDS


def address_of(request):
    """Who is asking, for the limits. One IPv6 home has a whole /64 network, so that counts as one."""
    host = request.client.host if request.client else ''
    try:
        ip = ipaddress.ip_address(host.split('%')[0])
    except ValueError:
        return host
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)
