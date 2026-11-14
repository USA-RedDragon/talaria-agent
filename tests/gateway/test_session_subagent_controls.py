"""Desktop's subagent Steer / Stop are served by the shared owner (dokterdok N56)."""
import json
from pathlib import Path
import subprocess
import sys

from tests.gateway.fixtures.local_recovery_probe import child_env


def test_desktop_subagent_steer_and_stop_reach_only_this_sessions_children(tmp_path):
    """Before: the owner answered -32601 and the legacy fallback ran the sidecar handler, which
    never holds an authority session, so Steer/Stop always read as rejected."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/subagent_controls_peer.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((home / 'receipt.json').read_text())
    assert receipt['owned'] == {'steer': {'status': 'queued', 'subagent_id': 'owned', 'text': 'check owned'},
                                'stop': {'found': True, 'subagent_id': 'owned'}}, receipt
    assert receipt['sibling'] == {'steer': {'status': 'rejected', 'subagent_id': 'sibling', 'text': 'check sibling'},
                                  'stop': {'found': False, 'subagent_id': 'sibling'}}, receipt
    assert receipt['delivered'] == {'owned': [['check owned'], 1], 'sibling': [[], 0],
                                    'rebuilt': [['check rebuilt'], 1]}, receipt
    assert receipt['late']['status'] == 'rejected', receipt


def test_desktop_steer_wakes_a_subagent_waiting_on_its_job_and_stop_rings_its_wait(tmp_path):
    """A waiting child has no next tool result: the text must wake it (answer ``delivered``), not sit queued."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/subagent_controls_peer.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    wake = json.loads((home / 'receipt.json').read_text())['wake']
    assert wake == {'steer': {'status': 'delivered', 'subagent_id': 'waiting', 'text': 'hello?'},
                    'messages': ['hello?'], 'rung': True, 'steered': [], 'stop': {'found': True, 'subagent_id': 'waiting'},
                    'stop_rung': True}, wake


def test_desktop_subagent_controls_reach_every_child_the_dock_lists(tmp_path):
    """A background child whose parent agent was rebuilt or evicted stays in ``subagent.list`` (it
    follows the conversation's durable owner id). Before: Stop on that row answered ``found: false``
    ("no longer running"), Steer was rejected and the tail was empty, because control and tail matched
    only children of the resident parent object."""
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/subagent_controls_peer.py')],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((home / 'receipt.json').read_text())
    assert receipt['listed'] == ['owned', 'rebuilt'], receipt
    assert receipt['rebuilt'] == {'steer': {'status': 'queued', 'subagent_id': 'rebuilt', 'text': 'check rebuilt'},
                                  'stop': {'found': True, 'subagent_id': 'rebuilt'}}, receipt
    assert receipt['tail'] == {'owned': 'owned transcript', 'sibling': '', 'rebuilt': 'rebuilt transcript'}, receipt
