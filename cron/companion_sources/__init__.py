"""The companion's world-feed adapters (see cron/companion_feed.py).

Adding a source: write one module here with an ``Adapter`` subclass, then add it to ``ADAPTERS``.
"""

from cron.companion_sources.arxiv import ArxivAdapter
from cron.companion_sources.github import GitHubAdapter
from cron.companion_sources.hn import HackerNewsAdapter
from cron.companion_sources.homelab import HomelabAdapter
from cron.companion_sources.local_news import LocalNewsAdapter
from cron.companion_sources.loops import OpenLoopsAdapter
from cron.companion_sources.wire import WireNewsAdapter

ADAPTERS = [
    OpenLoopsAdapter,
    GitHubAdapter,
    HackerNewsAdapter,
    ArxivAdapter,
    LocalNewsAdapter,
    HomelabAdapter,
    WireNewsAdapter,  # off by default (settings.sources.wire = true turns it on)
]

__all__ = ["ADAPTERS"]
