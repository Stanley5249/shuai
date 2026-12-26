import tempfile
import unittest
from pathlib import Path

from run import scores


class PairedGames(unittest.TestCase):
    def test_counts_draws_and_rejects_incomplete_or_repeated_seats(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "games.csv"
            first = "seed,seat,result,ticks\n42,0,W,200\n"
            path.write_text(first + "42,1,D,2000\n", newline="\n")
            self.assertEqual(scores(path, 42, 1), {"W": 1, "D": 1})
            for other in ("", "42,0,L,500\n", "43,1,L,400\n", "42,1,?,1\n"):
                path.write_text(first + other, newline="\n")
                with self.assertRaises(ValueError):
                    scores(path, 42, 1)
