"""Command text that names a created path through a variable, an env assignment or a wrapper program."""

import pytest

from tools import created_paths as cp

CWD = "/home/u/proj"

CASES = [
    ('git -C ~/proj worktree add ~/spare/wt-a -b br', ("home", "spare/wt-a")),
    ('git --no-pager worktree add ~/spare/q11', ("home", "spare/q11")),
    ('git worktree add "$HOME/spare/q1" HEAD', ("home", "spare/q1")),
    ('wt=$HOME/spare/q3; git worktree add "$wt" HEAD', ("home", "spare/q3")),
    ('WT="$HOME/spare/q4"\ngit worktree add "$WT" -b x', ("home", "spare/q4")),
    ("bash -c 'git worktree add ~/spare/q5'", ("home", "spare/q5")),
    ('flock /l git worktree add ~/spare/q8', ("home", "spare/q8")),
    ('timeout 60 git worktree add ~/spare/q9', ("home", "spare/q9")),
    ('env CARGO_TARGET_DIR=$HOME/spare/wx-p2check-target cargo test', ("home", "spare/wx-p2check-target")),
    ('CARGO_TARGET_DIR=$HOME/spare/t2 cargo build', ("home", "spare/t2")),
    ('systemd-run --user --wait --pipe env CARGO_TARGET_DIR=$HOME/spare/t3 cargo test', ("home", "spare/t3")),
    ("flock /l sh -c 'CARGO_TARGET_DIR=/home/u/spare/t4 cargo test'", ("abs", "/home/u/spare/t4")),
    ('cargo test --target-dir ~/spare/t5', ("home", "spare/t5")),
    ('export CARGO_TARGET_DIR=$HOME/spare/t6; cargo test', ("home", "spare/t6")),
    ('cd ~/proj && CARGO_TARGET_DIR=~/spare/q13 cargo test', ("home", "spare/q13")),
]


@pytest.mark.parametrize("command,expected", CASES)
def test_command_names_its_created_path(command, expected):
    assert expected in cp.command_candidates(command, CWD)["paths"]


def test_plain_command_without_paths_names_nothing():
    assert cp.command_candidates("cargo test", CWD)["paths"] == []
