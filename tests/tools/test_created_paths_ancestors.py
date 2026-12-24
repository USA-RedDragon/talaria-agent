import posixpath
import random

import tools.created_paths as cp


def _reference(path):
    out = []
    while True:
        parent = posixpath.dirname(path)
        if parent == path:
            return out
        out.append(parent)
        path = parent


def test_ancestors_match_dirname_for_every_shape():
    rng = random.Random(3)
    shapes = ["/", "/a", "/a/b", "a", "a/b", "", "/a/", "/a//b", "//a", "/a/b/", "./a", "/a/./b", "docker-volume:v",
              "/ä/ß c/d", "///"]
    for _ in range(300):
        parts = [rng.choice(["a", "bb", "", ".", "..", "c d"]) for _ in range(rng.randrange(6))]
        shapes.append(rng.choice(["/", ""]) + "/".join(parts) + rng.choice(["", "/"]))
    for path in shapes:
        assert cp._ancestors(path) == _reference(path), path


def test_a_normalized_path_needs_no_dirname(monkeypatch):
    calls = []
    real = posixpath.dirname
    monkeypatch.setattr(posixpath, "dirname", lambda p: calls.append(p) or real(p))
    assert cp._ancestors("/home/u/w/d1/f2") == ["/home/u/w/d1", "/home/u/w", "/home/u", "/home", "/"]
    assert not calls
