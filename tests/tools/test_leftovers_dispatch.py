import os
import sys
from types import SimpleNamespace

from agent import file_safety
import tools.created_paths as cp


def test_bulk_device_policy_resolves_once_but_checks_every_path(tmp_path, monkeypatch):
    home = tmp_path / "device"
    home.mkdir()
    link = home / ".netrc"
    link.symlink_to("first")
    binding = SimpleNamespace(device_id="device", dir=str(home / "work"))
    conn = SimpleNamespace(home=str(home))
    checked = []
    resolutions = []
    resolve = os.path.realpath

    def observe(path, *args, **kwargs):
        if str(path).startswith(str(home) + "/"):
            resolutions.append(path)
        return resolve(path, *args, **kwargs)

    def check(device, path):
        checked.append(path)
        denied = file_safety.build_write_denied_paths(device.home)
        prefixes = file_safety.build_write_denied_prefixes(device.home)
        approval = file_safety._approval_paths_by_key(device.home)
        if path in denied or path.startswith(tuple(prefixes)):
            return "denied"
        if path in approval:
            return "approval"

    core = SimpleNamespace(upload_resolution=lambda session: SimpleNamespace(binding=binding),
                           hub=lambda: SimpleNamespace(device=lambda key: conn), device_write_denial=check)
    monkeypatch.setitem(sys.modules, "hermes_device_core", core)
    monkeypatch.setattr(os.path, "realpath", observe)
    denial = cp._bulk_device_check("chat")
    assert denial(binding.dir) == "it is, or holds, the chat's bound folder"
    assert denial(str(home / "first")) == "denied"
    first = resolutions.copy()
    assert first
    assert denial(str(home / ".ssh/key")) == "denied"
    assert denial(str(home / ".bashrc")) == "approval"
    paths = [str(home / f"out{i}") for i in range(300)]
    assert not any(map(denial, paths))
    assert checked[3:] == paths
    assert resolutions == first
    link.unlink()
    link.symlink_to("second")
    assert str(home / "second") in file_safety.build_write_denied_paths(str(home))
    again = cp._bulk_device_check("chat")
    assert again(str(home / "second")) == "denied"
    assert again(str(home / "first")) == ""
