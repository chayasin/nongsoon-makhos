import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train.pgn_parser import playok_to_coord
from engine.makhos import MakhosState

state = MakhosState()
legal = state.get_legal_moves()
print("Legal Moves:", legal)
print("PlayOK 25 to 22:", playok_to_coord("25"), "->", playok_to_coord("22"))
print("PlayOK 27 to 23:", playok_to_coord("27"), "->", playok_to_coord("23"))
