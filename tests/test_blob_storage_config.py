import pytest


def test_each_profile_loads_its_own_config_and_gets_its_own_s3_namespace(tmp_path, monkeypatch):
    import blob_storage as blobs
    import hermes_cli.config_effective

    default = tmp_path / "hermes"
    profile = default / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(default))
    paths = []

    def config(path, *, fail_closed):
        assert fail_closed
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
