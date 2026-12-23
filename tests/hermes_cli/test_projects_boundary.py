from argparse import ArgumentParser
from contextlib import contextmanager

import persistence_assembly

from hermes_cli.projects_cmd import build_parser, projects_command
from hermes_constants import get_hermes_home


def test_project_list_uses_profile_repository(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen = []

    class Projects:
        def get_active_id(self):
            return None

        def list_projects(self, *, include_archived):
            assert include_archived
            return []

    @contextmanager
    def open_projects(home):
        seen.append(home)
        yield Projects()

    monkeypatch.setattr(persistence_assembly, "open_projects", open_projects, raising=False)
    parser = ArgumentParser()
    build_parser(parser.add_subparsers())
    assert projects_command(parser.parse_args(["project", "list", "--all"])) == 0
    assert "No projects yet" in capsys.readouterr().out
    assert seen == [get_hermes_home()]
    assert not (tmp_path / "projects.db").exists()
