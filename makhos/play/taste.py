"""
Beauty as a number: pieces given + 1.5 x pieces taken at once + 2.5 if it also wins, and a little for a ร่ม.

Fitted to pairs of tricks that the owner of the project compared, and rounded (docs/lab-notes/43-what-the-owner-finds-beautiful.md).
"""
import numpy as np

from makhos.play import forced


def taste(given, taken, king, score):
    """Beauty of any trick: what is given, what is taken at once, a ร่ม, and the score for us after it."""
    return given + 1.5 * taken + 2.5 * float(np.clip((forced.chance(score) - 0.5) / 0.3, 0, 1)) + 0.25 * bool(king)
