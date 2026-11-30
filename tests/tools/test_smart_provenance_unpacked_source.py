"""Smart approval: a Code from External card for a build in a tree unpacked from a tarball or zip the session
downloaded from a known forge offers that repo as the source.

Invariants:
  1. A command that builds or runs in (or names) a folder the session unpacked from an archive it downloaded from a
     forge repo (``github.com/owner/repo``: an archive, codeload, API tarball or release asset URL) gets the repo's
     source on its card, as a clone of the repo does. The unpack is ``tar -x``/``bsdtar -x``/``unzip`` into a folder
     (``-C``, ``-d`` or after ``cd``), of the downloaded file or of the download piped into it.
  2. The grant then covers later builds in that tree (clang++, cmake, make) and an unpack of the same repo; never a
     folder unpacked from another repo, from an archive of an unknown or non-forge origin, or from a look-alike host.
  3. The source the review model names without a host (``owner/repo``) counts as the forge the session downloaded
     that repo from, never as a guess: no download of that repo from a known forge, or two forges, offers nothing.
"""

from __future__ import annotations

import json

import pytest

from tools import approval_automode as A
from tools import approval_chat_grants as G
from tools.delegate_tool import _bind_approval_review_root
from tests.fixtures.storage_read import conversation
from tests.fixtures.legacy_seed import append_message, create_session, owner_store

SOURCE = "github.com/Themaister/parallel-rdp-standalone"
ARCHIVE = "https://github.com/Themaister/parallel-rdp-standalone/archive/refs/heads/master.tar.gz"
CODELOAD = "https://codeload.github.com/Themaister/parallel-rdp-standalone/tar.gz/refs/heads/master"
ZIP = "https://codeload.github.com/Themaister/parallel-rdp-standalone/zip/refs/heads/master"
API = "https://api.github.com/repos/Themaister/parallel-rdp-standalone/tarball/master"
RELEASE = "https://github.com/Themaister/parallel-rdp-standalone/releases/download/v1/src.tar.gz"

# What the card in the report ran, in the unpacked folder.
BUILD = ("cd {d}/x && mkdir -p out && time (for f in parallel-rdp/*.cpp vulkan/*.cpp; do echo $f; done | "
         "xargs -P 16 -I{{}} sh -c 'clang++ -std=c++17 -c {{}} -o out/$(echo {{}} | tr / _).o')")


class _Agent:
    def __init__(self, session_id, db=None, messages=None):
        self.session_id = session_id
        self._session_db = self.persistence = db
        self._approval_review_messages = messages


@pytest.fixture()
def db(tmp_path):
    database = owner_store(tmp_path)
    create_session(database, "root", source="cli")
    append_message(database, "root", "user", "Relift the N64 RDP")
    append_message(database, "root", "assistant", "Starting a subagent for it.")
    yield database
    database.close()


def _judge(source=None):
    def complete(stage, system, user, max_tokens):
        if stage == 1:
            return "<block>yes</block>"
        tail = f"<source>{source}</source>" if source else ""
        return ("<block>yes</block><category>Code from External</category>"
                f"<reason>builds a tarball downloaded this session</reason>{tail}")
    return complete


@pytest.fixture()
def strict_judge():
    A.set_complete_override(_judge())
    yield
    A.set_complete_override(None)


def _calls(*commands):
    out = [{"role": "user", "content": "go"}]
    for i, command in enumerate(commands):
        out.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}]})
        out.append({"role": "tool", "tool_call_id": f"t{i}", "content": json.dumps({"output": "ok"})})
    return out


def _child(db, messages):
    root = _Agent("root", db, conversation(db, "root"))
    child = _Agent("root-child", db, messages)
    _bind_approval_review_root(child, root, "build the RDP")
    child._delegate_depth = 1
    return child


def _review(child, command, cwd):
    return A.review("terminal", {"command": command}, agent=child, cwd=str(cwd), messages=child._approval_review_messages)


@pytest.mark.parametrize("fetch", [
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + " && mkdir x && tar -xzf a.tgz -C x --strip-components=1",
    "cd {d} && mkdir x && curl -fsSL " + CODELOAD + " | tar -xz -C x --strip-components=1",
    "cd {d} && mkdir x && wget -qO- " + API + " | tar xz -C x --strip-components=1",
    "cd {d} && curl -fsSLO " + RELEASE + " && mkdir x && tar xzf src.tar.gz -C x",
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + "; mkdir -p x; cd x && tar xzf ../a.tgz --strip-components=1",
    "cd {d} && wget -q -O a.zip " + ZIP + " && unzip -q a.zip -d x",
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + " && mkdir x && bsdtar -xf a.tgz -C x",
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + " && mkdir x && tar --extract --file=a.tgz --directory=x",
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + " && mkdir x && tar -x -z -f a.tgz -C x",
    "cd {d} && curl -fsSL -o a.tgz " + ARCHIVE + " && mkdir x && cd x && unzip ../a.tgz",
])
def test_build_in_an_unpacked_archive_offers_the_repo_source(db, strict_judge, tmp_path, fetch):
    child = _child(db, _calls(fetch.format(d=tmp_path)))
    verdict = _review(child, BUILD.format(d=tmp_path), tmp_path)
    assert verdict.decision == "block", fetch
    assert verdict.detail["grant_sources"] == [SOURCE], fetch


def test_download_and_unpack_in_separate_calls(db, strict_judge, tmp_path):
    child = _child(db, _calls(f"cd {tmp_path} && curl -fsSL -o a.tgz {ARCHIVE}",
                              f"cd {tmp_path} && mkdir x && tar -xzf a.tgz -C x --strip-components=1"))
    assert _review(child, BUILD.format(d=tmp_path), tmp_path).detail["grant_sources"] == [SOURCE]


def test_root_chat_download_and_subagent_unpack(db, strict_judge, tmp_path):
    append_message(db, "root", "assistant", "", tool_calls=[
        {"id": "r0", "type": "function", "function": {"name": "terminal", "arguments": json.dumps(
            {"command": f"cd {tmp_path} && curl -fsSL -o a.tgz {ARCHIVE}"})}}])
    append_message(db, "root", "tool", json.dumps({"output": "ok"}), tool_call_id="r0")
    child = _child(db, _calls(f"cd {tmp_path} && mkdir x && tar -xzf a.tgz -C x"))
    assert _review(child, BUILD.format(d=tmp_path), tmp_path).detail["grant_sources"] == [SOURCE]


def test_grant_covers_later_builds_in_that_tree_only(db, strict_judge, tmp_path):
    child = _child(db, _calls(
        f"cd {tmp_path} && curl -fsSL -o a.tgz {ARCHIVE} && mkdir x && tar -xzf a.tgz -C x --strip-components=1",
        f"cd {tmp_path} && curl -fsSL -o b.tgz https://github.com/other/repo/archive/refs/heads/main.tar.gz && mkdir y && tar -xzf b.tgz -C y",
        f"cd {tmp_path} && curl -fsSL -o c.tgz https://dl.example.com/c.tgz && mkdir z && tar -xzf c.tgz -C z",
        f"cd {tmp_path} && curl -fsSL -o d.tgz https://github.com.evil.example/Themaister/parallel-rdp-standalone/archive/m.tar.gz && mkdir w && tar -xzf d.tgz -C w",
        f"cd {tmp_path} && mkdir v && tar -xzf unknown.tgz -C v",
        f"cd {tmp_path} && curl -fsSL -o e.tgz {CODELOAD} && mkdir u && tar -xzf e.tgz -C u"))
    G.record_card_grant(db, "root", SOURCE)
    for command in (f"cd {tmp_path}/x && cmake -S . -B build -G Ninja", f"cd {tmp_path}/x/build && make -j8",
                    f"cd {tmp_path}/x && clang++ -std=c++17 -c vulkan/a.cpp -o a.o",
                    f"cd {tmp_path} && cmake -S x -B x/build && cmake --build x/build",
                    f"cd {tmp_path}/u && make", BUILD.format(d=tmp_path)):
        assert _review(child, command, tmp_path).decision == "allow", command
    for folder in ("y", "z", "w", "v"):  # another repo, another host, a look-alike host, a file never downloaded
        for command in (f"cd {tmp_path}/{folder} && cmake -S . -B build", f"cd {tmp_path}/{folder} && make",
                        f"cd {tmp_path}/x && make && cd ../{folder} && make"):
            assert _review(child, command, tmp_path).decision == "block", command


@pytest.mark.parametrize("fetch", [
    "cd {d} && curl -fsSL -o a.zip https://dl.example.com/a.zip && unzip a.zip -d x",
    "cd {d} && curl -fsSL https://dl.example.com/a.tgz | tar xz -C x",
    "cd {d} && mkdir x && tar -xzf nothing.tgz -C x",
    "cd {d} && curl -fsSL -o a.tgz https://github.com/Themaister/parallel-rdp-standalone/archive/m.tar.gz && tar -tzf a.tgz",
    "cd {d} && curl -fsSL -o a.tgz https://github.com/Themaister/parallel-rdp-standalone/archive/m.tar.gz && mkdir x && tar -czf b.tgz x",
    "cd {d} && curl -fsSL -o a.tgz https://github.com/Themaister/parallel-rdp-standalone/archive/m.tar.gz && mkdir x && tar -xzf a.tgz -C x2",
    "cd {d} && curl -fsSL https://pypi.org/simple/x/ -o a.tgz && mkdir x && tar xzf a.tgz -C x",
    "cd {d} && curl -fsSL -o a.tgz https://github.com/Themaister/parallel-rdp-standalone/archive/m.tar.gz; curl -fsSL -o a.tgz https://dl.example.com/b.tgz; mkdir x; tar xzf a.tgz -C x",
])
def test_unpack_without_a_forge_source_offers_nothing(db, strict_judge, tmp_path, fetch):
    child = _child(db, _calls(fetch.format(d=tmp_path)))
    verdict = _review(child, BUILD.format(d=tmp_path), tmp_path)
    assert "grant_sources" not in verdict.detail, fetch


def test_the_source_named_without_a_host_follows_the_session_download(db, tmp_path):
    # The unpack is not one the harness reads (python zipfile), so only the review model's field can name it.
    child = _child(db, _calls(f"cd {tmp_path} && curl -fsSL -o a.tgz {ARCHIVE} && python3 -c 'import tarfile;tarfile.open(\"a.tgz\").extractall(\"x\")'",
                              f"cd {tmp_path} && git clone https://gitlab.com/g/other-repo && curl -fsSL -o o.tgz https://gitlab.com/ns/dup/-/archive/m/dup-m.tar.gz"))
    other = f"cd {tmp_path}/elsewhere && make"
    for named, want in (("Themaister/parallel-rdp-standalone", [SOURCE]), ("themaister/PARALLEL-rdp-standalone", [SOURCE]),
                        ("github.com/Themaister/parallel-rdp-standalone", [SOURCE]),
                        ("Themaister/other-repo", None), ("g/other-repo", ["gitlab.com/g/other-repo"]),
                        ("ns/dup", ["gitlab.com/ns/dup"]), ("Themaister/*", None), ("Themaister/parallel-rdp-standalone, o/r", None),
                        ("evil.example/Themaister/parallel-rdp-standalone", None), ("Themaister", None)):
        A.set_complete_override(_judge(named))
        try:
            verdict = _review(child, other, tmp_path)
        finally:
            A.set_complete_override(None)
        assert verdict.detail.get("grant_sources") == want, named


def test_a_bare_name_is_not_a_source_without_any_download(db, tmp_path):
    child = _child(db, _calls(f"cd {tmp_path} && ls"))
    A.set_complete_override(_judge("Themaister/parallel-rdp-standalone"))
    try:
        verdict = _review(child, f"cd {tmp_path}/elsewhere && make", tmp_path)
    finally:
        A.set_complete_override(None)
    assert "grant_sources" not in verdict.detail
