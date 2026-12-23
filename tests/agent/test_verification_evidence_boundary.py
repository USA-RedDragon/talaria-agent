import persistence_assembly

from agent.verification_evidence import record_verify_run


def test_verify_result_is_recorded_in_profile_repository(monkeypatch, tmp_path):
    home = tmp_path / "profile"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "1")
    opened = []
    recorded = []

    class EvidenceRepository:
        def record(self, evidence, *, created_at):
            recorded.append((evidence, created_at))
            return 42

    def open_evidence(profile_home):
        opened.append(profile_home)
        return EvidenceRepository()

    monkeypatch.setattr(persistence_assembly, "open_verification_evidence", open_evidence)
    monkeypatch.setattr("agent.verification_evidence._project_facts", lambda root: {"root": str(root)})
    result = record_verify_run(root=tmp_path, session_id="session", ok=True, output="all green")

    assert result["id"] == 42
    assert opened == [home]
    assert len(recorded) == 1
    evidence, created_at = recorded[0]
    assert evidence.session_id == "session"
    assert evidence.root == str(tmp_path)
    assert evidence.output_summary == "all green"
    assert result["created_at"] == created_at
    assert not (home / "verification_evidence.db").exists()
