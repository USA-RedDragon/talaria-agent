"""A background job a waiting subagent watches shows in the chat's Activity panel and Stop reaches its owner (patch 0220).

The hub's Activity panel reads ``process.list`` of the parent session and its Stop button sends ``process.kill``.
The real gateway, delegation and terminal tool run against a loopback model (tests/gateway/fixtures/waiting_job_peer.py);
the ``device`` variant runs the job through the non-local spawn path a Talaria device job takes.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env


@pytest.fixture(scope='module', params=['local', 'device', 'device-rebuilt'])
def receipt(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('waiting-job-' + request.param)
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir()
    user.mkdir()
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), WAITING_JOB_BACKEND=request.param.split('-')[0],
               WAITING_JOB_REBUILT='1' if request.param.endswith('rebuilt') else '',
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/waiting_job_peer.py')],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=150, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads((home / 'receipt.json').read_text())
    data['backend'] = request.param.split('-')[0]
    return data


def test_the_job_a_waiting_subagent_watches_is_in_the_chats_activity_list(receipt):
    jobs = [r for r in receipt['registry'] if r['command'] == 'sleep 600']
    assert len(jobs) == 1, receipt['registry']
    # The chat's own roster still lists the waiting subagent; the process list must follow the same roster.
    assert [r['status'] for r in receipt['subagents']] == ['waiting'], receipt['subagents']
    assert jobs[0]['has_env'] == (receipt['backend'] == 'device'), jobs
    listed = [p for p in receipt['listed'] if p['command'] == 'sleep 600']
    assert [p['status'] for p in listed] == ['running'], (receipt['listed'], receipt['registry'])
    assert listed[0]['session_id'] == jobs[0]['id']
    # Another chat sees nothing of it.
    assert receipt['foreign_listed'] == []


def test_stop_from_the_hub_kills_the_job_and_tells_the_waiting_subagent(receipt):
    assert receipt['kill']['status'] == 'killed', receipt['kill']
    assert receipt['foreign_kill']['message'] == 'process_not_found', receipt['foreign_kill']
    assert any('sleep 600' in text for text in receipt['child_told']), receipt['child_told']
    after = next(r for r in receipt['registry_after'] if r['command'] == 'sleep 600')
    assert after['exited'] and after['reason'] == 'killed', after
