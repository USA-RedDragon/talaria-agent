import pytest


def test_each_profile_loads_its_own_config_and_gets_its_own_s3_namespace(tmp_path, monkeypatch):
    import blob_storage as blobs
    import hermes_cli.config_effective

    default = tmp_path / "hermes"
    profile = default / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(default))
    paths = []

    def config(path, *, fail_closed, read_only):
        assert fail_closed and read_only
        paths.append(path)
        return {"blob_storage": {"driver": "s3", "s3": {"bucket": "blobs", "prefix": "installation"}}}

    class Client:
        def __init__(self):
            self.keys = []

        def put_object(self, *, Bucket, Key, Body, ContentType):
            self.keys.append(Key)

    client = Client()
    monkeypatch.setattr(hermes_cli.config_effective, "load_user_config_effective", config)
    monkeypatch.setattr(blobs, "_new_s3_client", lambda unused: client, raising=False)
    blobs.storage_for_home(default).put("uploads/receipt", b"default")
    blobs.storage_for_home(profile).put("uploads/receipt", b"workspace")
    assert paths == [default / "config.yaml", profile / "config.yaml"]
    assert client.keys == ["installation/default/uploads/receipt", "installation/profiles/work/uploads/receipt"]


def test_a_bad_configuration_does_not_fall_back_to_local_storage(tmp_path, monkeypatch):
    import blob_storage as blobs
    import hermes_cli.config_effective

    monkeypatch.setattr(hermes_cli.config_effective, "load_user_config_effective",
                        lambda *args, **kwargs: {"blob_storage": "s3"})
    with pytest.raises(ValueError, match="config must be a mapping"):
        blobs.storage_for_home(tmp_path)


def test_storage_resolution_does_not_write_or_displace_a_normal_config_backup(tmp_path, monkeypatch):
    from blob_storage import Filesystem, storage_for_home
    from hermes_cli.config_effective import load_user_config_effective

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config = home / "config.yaml"
    config.write_text("blob_storage:\n  driver: filesystem\n", encoding="utf-8")

    assert isinstance(storage_for_home(home), Filesystem)
    assert set(home.iterdir()) == {config}
    assert load_user_config_effective(config)["blob_storage"] == {"driver": "filesystem"}
    assert list((home / "backups" / "config").glob("config.yaml.good.*"))


def test_storage_resolution_fails_closed_after_config_is_corrupted(tmp_path, monkeypatch):
    from blob_storage import Filesystem, storage_for_home
    from hermes_yaml import YAMLError

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config = home / "config.yaml"
    config.write_text("blob_storage:\n  driver: filesystem\n", encoding="utf-8")
    assert isinstance(storage_for_home(home), Filesystem)

    config.write_text("blob_storage: [unfinished", encoding="utf-8")
    with pytest.raises(YAMLError):
        storage_for_home(home)
    config.write_text("- invalid config root\n", encoding="utf-8")
    with pytest.raises(TypeError, match="root is not a mapping"):
        storage_for_home(home)
    assert set(home.iterdir()) == {config}
