"""trivideo.movie: where a movie goes and the frames it is given (no ROM)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from trivideo import movie  # noqa: E402


def test_a_part_never_takes_the_whole_movies_file():
    out = Path("/m")
    assert movie.movie_path(out, "full-run", 0, 123884, True) == out / "full-run.mp4"
    assert movie.movie_path(out, "full-run", 600, 1200, False) == out / "full-run.600-1200.mp4"


def test_frames_name_their_stages_by_index_and_the_last_holds():
    view = lambda canvas, t: (canvas, 0.0, 0.0, 1.0, 4, 4, t, 0, 0, 0)  # noqa: E731
    frames = [[view("b", 0), view("a", 0)], [view("b", 1), view("a", 1)]]
    placed = movie.placed_frames(frames, ["a", "b"], 4, 1, 4)
    assert len(placed) == 3
    assert [v[0] for v in placed[0]] == [1, 0]
    assert placed[0][0][6] == 1, "frame 1 shows stage frame 1"
    assert placed[1] == placed[2] == placed[0], "past the picture the last frame holds"
