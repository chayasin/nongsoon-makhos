"""Where things are kept. Everything else in the package takes its folders from here."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PACKAGE)
DATA = os.path.abspath(os.environ.get('MAKHOS_DATA') or os.path.join(ROOT, 'data'))  # games, endgame table; not in git
MODELS = os.path.join(ROOT, 'models')  # neural networks of the first approach
WEIGHTS = os.path.join(PACKAGE, 'engine', 'weights')  # what the engine plays with
STATIC = os.path.join(PACKAGE, 'web', 'static')
GAMES = os.path.join(DATA, 'nnue')  # self-play games of the engine
