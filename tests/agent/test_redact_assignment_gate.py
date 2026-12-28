import json
from unittest.mock import patch

import pytest

from agent import redact


def test_source_and_log_results_skip_impossible_assignment_scans(monkeypatch):
    class Unexpected:
        def search(self, text):
            pytest.fail("scanned assignment names without a possible credential field")

        def sub(self, *args):
            pytest.fail("scanned JSON strings without a possible credential field")

    monkeypatch.setattr(redact, "_CFG_SECRET_WORD_RE", Unexpected())
    monkeypatch.setattr(redact, "_ENV_SECRET_WORD_RE", Unexpected())
    monkeypatch.setattr(redact, "_JSON_ANY_KEY_FIELD_RE", Unexpected())
    for line in ('row = load(path="repo/test.py", status="ok")', 'test_module.py::test_case PASSED 🟢'):
        text = json.dumps({"output": (line + "\n") * 80}, ensure_ascii=False)
        assert redact.redact_derived_text(text) == text


def test_assignment_gate_exact_masks():
    value = "OpaqueFixture9876"
    keys = [
        *redact._PYTHON_REPR_SECRET_KEYS, *redact._PYTHON_REPR_ENV_SUFFIXES,
        *redact._PYTHON_REPR_CREDENTIAL_SUFFIXES, *redact._SECRET_ENV_WORDS.split("|"),
        "cookie", "set-cookie", "mysql_pwd", "sshpass", "pgpassword", "X-Auth-Token",
        "api key", "api.key", "client-key-data", "client_secret", "SessionTokenValue",
        "db.password", "AWS_ACCESS_KEY", "DB_CREDENTIAL", "X-Api-Key", "Auth",
    ]
    for name in keys:
        for key in (name, name.upper(), name.lower().translate(str.maketrans("ksi", "Kſİ")), name.replace("i", "ı")):
            raw = json.dumps({key: value}, ensure_ascii=False)
            text = f"{key}={value}\n{key}: {value}\n{raw}\n{json.dumps(raw)}\n{ {key: value}!r}"
            for nonreusable in (False, True):
                with patch.object(redact, "_assignment_possible", return_value=True):
                    expected = redact._redact_assignments(text, mask_nonreusable=nonreusable)
                assert redact._redact_assignments(text, mask_nonreusable=nonreusable) == expected
