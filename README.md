# Talaria Agent

Talaria Agent is based on [Hermes Agent](https://github.com/NousResearch/hermes-agent) by
[Nous Research](https://nousresearch.com) (MIT). It is a downstream of that project with the changes
Talaria needs on top, and it is not affiliated with or endorsed by Nous Research.

Why Talaria builds on Hermes Agent, and why it is a fork: [the Talaria docs](https://usa-reddragon.github.io/talaria/about/why-hermes.html). How the fork is kept in sync, and which changes could go back upstream: [FORK.md](FORK.md).

- Command: `talaria-agent` (and `talaria-agent-acp`). The old `hermes` command still works as an alias.
- Image: `ghcr.io/usa-reddragon/talaria-hermes`, tagged `v<upstream version>-t<n>`.
- Compatibility: the data directory (`~/.hermes`, `HERMES_HOME`), `HERMES_*` environment variables,
  `hermes_*` Python modules, plugin entry points and wire ids keep their Hermes names, so Hermes Agent
  plugins and configuration work unchanged.
- Documentation: the [Hermes Agent documentation](https://hermes-agent.nousresearch.com/docs/) describes
  what this project shares with it. It does not cover the additions listed in FORK.md.

## Install

Run the image, or install from a checkout with [uv](https://docs.astral.sh/uv/):

```bash
docker run --rm ghcr.io/usa-reddragon/talaria-hermes:latest-stable talaria-agent --help
uv sync --locked --extra all && uv run talaria-agent
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md), which are upstream's guides and apply here.
CI runs lint and the tests on every push and pull request. Releases are cut from `main` by the Release
workflow.

## License

MIT. See [LICENSE](LICENSE): the copyright notice of Nous Research is kept, with this project's added.
