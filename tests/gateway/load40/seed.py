from pathlib import Path

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from tests.fixtures.storage_seed import seed_messages, seed_session

store = SessionStore(Path("/work/state/sessions"), GatewayConfig())
for n in range(210):
    sid = f"chat-{n}"
    seed_session(store.persistence, sid, "cli", title=f"Draft {n}")
    seed_messages(store.persistence, sid, {"role": "user", "content": f"question {n}"})
store.close_all_db_handles()
