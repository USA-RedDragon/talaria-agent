"""ACP adapter stderr logging must go through RedactingFormatter.

``_setup_logging`` clears root handlers and installs its own stderr handler;
before the fix it used a plain ``logging.Formatter`` — zero redaction on a
surface that logs request/response internals. See issue #77484.
"""

import logging

from acp_adapter.entry import _setup_logging

SECRET = "sk-proj-AbCdEf1234567890SecretValue999"


def test_acp_stderr_handler_redacts_secrets():
    saved_handlers = logging.getLogger().handlers[:]
    saved_level = logging.getLogger().level
    try:
        _setup_logging()
        root = logging.getLogger()
        assert root.handlers, "ACP logging setup installed no handler"
        handler = root.handlers[0]
        assert isinstance(handler, logging.StreamHandler)
        record = logging.LogRecord(
            name="acp.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="request failed: OPENROUTER_API_KEY=%s",
            args=(SECRET,),
            exc_info=None,
        )
        out = handler.format(record)
        assert SECRET not in out
        assert "OPENROUTER_API_KEY=" in out
    finally:
        root = logging.getLogger()
        root.handlers.clear()
        for h in saved_handlers:
            root.addHandler(h)
        root.setLevel(saved_level)


def test_acp_reserves_stdout_when_agent_logging_uses_stdout_target(monkeypatch, capsys):
    import hermes_logging

    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    hermes_logging._reset_queued_handlers()
    try:
        _setup_logging()
        hermes_logging.setup_logging()
        logging.getLogger("acp.test").warning("ACP log witness")
        hermes_logging.flush_log_queue()
        out, err = capsys.readouterr()
        assert out == ""
        assert "ACP log witness" in err
    finally:
        hermes_logging._reset_queued_handlers()
        root.handlers[:] = [h for h in saved_handlers if not getattr(h, "_hermes_queue", False)]
        root.setLevel(saved_level)
