from hermes_constants import apply_scratch_tmp_env, get_scratch_dir


def test_scratch_temp_defaults_to_home(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_SCRATCH_ROOT", raising=False)
    assert get_scratch_dir(tmp_path, prune=False) == tmp_path / "cache" / "scratch"


def test_child_temp_uses_its_own_configured_root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    scratch = tmp_path / "scratch"
    other = tmp_path / "other"
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(other))
    env = {"HERMES_HOME": str(home), "HERMES_SCRATCH_ROOT": str(scratch)}
    assert apply_scratch_tmp_env(env)
    assert env["TMPDIR"] == str(scratch / "cache" / "scratch")
    assert (scratch / "cache" / "scratch").is_dir()
    assert not home.exists()
    assert not other.exists()


def test_scratch_preserves_named_profile_isolation(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(root))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    first = tmp_path / "home" / "profiles" / "first"
    second = tmp_path / "home" / "profiles" / "second"
    assert get_scratch_dir(first, prune=False) == root / "profiles" / "first" / "cache" / "scratch"
    assert get_scratch_dir(second, prune=False) == root / "profiles" / "second" / "cache" / "scratch"
    assert not first.exists()
    assert not second.exists()


def test_scratch_separates_homes_outside_the_installation(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_scratch_root

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "install"))
    root = tmp_path / "scratch"
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(root))
    first = get_hermes_scratch_root(tmp_path / "one" / "profiles" / "same")
    second = get_hermes_scratch_root(tmp_path / "two" / "profiles" / "same")
    assert first.is_relative_to(root) and second.is_relative_to(root)
    assert first != second
    assert get_hermes_scratch_root() == root


def test_external_dependency_caches_use_scratch_without_overriding_explicit_paths(tmp_path):
    root = tmp_path / "scratch"
    explicit_cache = tmp_path / "custom-cache"
    env = {
        "HERMES_HOME": str(tmp_path / "home"), "HERMES_SCRATCH_ROOT": str(root),
        "XDG_CACHE_HOME": str(explicit_cache), "TMPDIR": str(tmp_path / "user-tmp"),
    }
    assert not apply_scratch_tmp_env(env)
    assert env["XDG_CACHE_HOME"] == str(explicit_cache)
    assert env["UV_CACHE_DIR"] == str(root / ".cache" / "uv")
    assert env["UV_PYTHON_INSTALL_DIR"] == str(root / ".local" / "share" / "uv" / "python")
    assert env["UV_TOOL_DIR"] == str(root / ".local" / "share" / "uv" / "tools")
    assert env["npm_config_cache"] == str(root / ".cache" / "npm")
    assert not root.exists()
