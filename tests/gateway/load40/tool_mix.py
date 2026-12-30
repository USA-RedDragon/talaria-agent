"""Fixed 400-response cycle, scaled from t267 dispatch closes (not log markers)."""

from pathlib import Path
import sys

INBOUND = "--inbound" in sys.argv
FACTOR = 4 if "--large-output" in sys.argv else 1
assert FACTOR == 1 or INBOUND

ROOT = Path("/work/files")


def prepare(home):
    for t in range(25):
        (ROOT / f"trial-{t}").write_text(
            "".join(
                (f"sample-{t}-{i} result: steady workspace measurement" + "\n") * FACTOR
                for i in range(320)
            )
        )
        name = f"load40-{t}"
        path = home / "skills" / name
        path.mkdir(parents=True)
        (path / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Compare workspace observations.\n---\n# Trial {t}\n"
            + "Confirm the recorded output and compare against the previous measurements.\n"
            * 24
        )


def verify(lane, t, name, args, val, sid):
    assert not val.get("error"), (lane, t, name, str(val)[:350])
    if name == "terminal":
        assert val["exit_code"] == 0 and f"sample-{t}-0 " in val["output"]
        assert f"row {t}" in (ROOT / f"stream-{lane}").read_text().splitlines()
    elif name == "read_file":
        assert f"sample-{t}-59 " in val["content"]
    elif name == "write_file":
        assert (
            val["bytes_written"] and Path(args["path"]).read_text() == args["content"]
        )
    elif name == "execute_code":
        if INBOUND:
            for j in range(1 + int(slot(lane, t) % 3 == 0)):
                assert (
                    ROOT / f"proof-{lane}-{t}-{j}"
                ).read_text() == f"verified {lane} {t}"
        assert (
            val["status"] == "success"
            and val["tool_calls_made"] == nested(lane, t)
            and f"verified-{lane}-{t}" in val["output"]
        ), str(val)[:400]
    elif name == "search_files":
        assert args["pattern"] in str(val["matches"])
    elif name == "todo_list":
        assert val["todos"] == args["todos"]
    elif name == "skill_view":
        assert "Confirm the recorded" in str(val), str(val)[:200]
    elif name == "leftovers":
        assert val["ok"] and val["chat"] == sid, val
    elif name == "delegate_task":
        assert "subagents" in val, val
    elif name == "process_manage":
        assert "processes" in val, val
    else:
        raise AssertionError(name)


def slot(lane, t):
    return (73 * (40 * t + lane)) % 400


def nested(lane, t):
    n = slot(lane, t)
    return 4 + int(n < 59) if n < 186 else 0


def directory(lane, t):
    return sum(186 <= slot(lane, i) < 309 for i in range(t + 1)) % 2


def calls(lane, t):
    n = slot(lane, t)
    path = str(ROOT / f"trial-{t}")
    todo = (
        "todo_list",
        dict(
            todos=[dict(id="check", content=f"Check report {t}", status="in_progress")]
        ),
    )
    if n < 186:
        count = nested(lane, t)
        code = f"""from hermes_tools import read_file,terminal
p={path!r}
for offset in range(1,{(count - 1) * 72},72):
 r=read_file(p,offset=offset,limit=72)
 assert 'sample-{t}-' in r['content']
s=terminal('head -n 72 '+p)
assert s['exit_code']==0 and 'sample-{t}-71 ' in s['output']
print('verified-{lane}-{t}',len(s['output']))"""
        if INBOUND:
            code = f"""from hermes_tools import read_file,terminal,write_file
p={path!r}
for offset in range(1,{(count - 2 - int(n % 3 == 0)) * 12},12):
 r=read_file(p,offset=offset*{FACTOR},limit={12 * FACTOR})
 assert 'sample-{t}-' in r['content']
for j in range({1 + int(n % 3 == 0)}):
 w=write_file('{ROOT}/proof-{lane}-{t}-'+str(j),'verified {lane} {t}')
 assert w['bytes_written']
s=terminal('head -n {72 * FACTOR} '+p)
assert s['exit_code']==0 and 'sample-{t}-71 ' in s['output']
print('verified-{lane}-{t}',len(s['output']))"""
        primary = ("execute_code", dict(code=code))
    elif n < 309:
        lines = (
            (12, 72, 144, 288)[n % 4]
            if not INBOUND
            else (12, 12, 18, 240)[n % 4] * FACTOR
        )
        primary = (
            "terminal",
            dict(
                command=f'cd {ROOT}/dir-{directory(lane, t)} && printf "row {t}\\n" >> {ROOT}/stream-{lane} && head -n {lines} {path}'
            ),
        )
    elif n < 395:
        primary = ("read_file", dict(path=path, limit=60 * FACTOR))
    else:
        primary = todo
    # Permute second calls separately; never duplicate a tool within a batch.
    m = (n * 37 + 19) % 400
    if m < 24:
        second = ("skill_view", dict(name=f"load40-{t}"))
    elif m < 41:
        second = ("delegate_task", dict(action="list"))
    elif m < 68:
        second = (
            "search_files",
            dict(path=path, pattern=f"sample-{t}-19 ", target="content"),
        )
    elif m < 100:
        second = todo
    elif m < 122:
        second = ("leftovers", dict(action="list"))
    elif m < 132:
        second = (
            "write_file",
            dict(path=str(ROOT / f"mix-{lane}-{t}"), content=f"validated {lane} {t}"),
        )
    elif m < 162:
        second = ("process_manage", dict(action="list"))
    else:
        return [primary]
    assert primary[0] != second[0]
    return [primary, second]
