# Runs inside the kittykat gateway container: one summary call on the production route; JSON in on stdin.
import json, os, sys
os.environ.setdefault("HERMES_SITE", "")
req = json.load(sys.stdin)
try:
    from hermes_cli.plugins import discover_plugins
    discover_plugins()
except Exception as e:
    print(f"plugins: {type(e).__name__}: {e}", file=sys.stderr)
from agent.auxiliary_client import call_llm
kw = {k: v for k, v in req.items() if k in ("provider", "model") and v}
r = call_llm("compression", messages=req["messages"], max_tokens=req.get("max_tokens") or 16000, timeout=600, **kw)
msg = r.choices[0].message
print(json.dumps({"reply": msg.content or "", "model": getattr(r, "model", None)}))
