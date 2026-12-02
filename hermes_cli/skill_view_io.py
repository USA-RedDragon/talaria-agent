"""Write side of the dashboard Skills view: validate, create/edit scopes, delete.

Export, import and draft live in ``hermes_cli.skill_bundle``.  Every function runs inside the
caller's profile scope and raises ``HTTPException`` with a plain sentence.
"""

from __future__ import annotations

from typing import Any, Optional

import hermes_yaml as yaml
from fastapi import HTTPException

from hermes_cli import skill_view as sv


def _check(cid: str, status: str, message: str) -> dict[str, str]:
    return {"id": cid, "status": status, "message": message}


def _split_frontmatter(content: str) -> tuple[Optional[dict], Optional[str], str]:
    """``(mapping, error, body)``: the parsed front matter, why it did not parse, the text after it."""
    from tools.skill_manager_tool import _FRONTMATTER_END_RE
    text = content.lstrip("\ufeff")
    if not text.strip():
        return None, "The file is empty.", ""
    if not text.startswith("---"):
        return None, "The file must start with a front matter block between two --- lines.", text
    end = _FRONTMATTER_END_RE.search(text[3:])
    if not end:
        return None, "The front matter is not closed with a --- line.", ""
    try:
        parsed = yaml.safe_load(text[3:end.start() + 3])
    except yaml.YAMLError as exc:
        return None, f"The front matter is not valid YAML: {exc}".replace("\n", " "), ""
    if not isinstance(parsed, dict):
        return None, "The front matter must be key: value lines.", ""
    return parsed, None, text[end.end() + 3:]


def validate_skill(name: str, content: str, scope: Optional[str] = None, project: Optional[str] = None,
                   editing: Optional[str] = None) -> dict[str, Any]:
    """Run the create-path validators on a draft and report each as a check. Writes nothing."""
    from agent.skill_utils import get_skill_desc_limit
    from tools.skill_manager_tool import (
        MAX_SKILL_CONTENT_CHARS, _find_skill, _validate_name, _description_budget_error)

    fm, fm_err, body = _split_frontmatter(content)
    checks = [_check("frontmatter", "error", fm_err) if fm is None
              else _check("frontmatter", "ok", "Front matter found.")]
    fm_name = str(fm.get("name") or "").strip() if fm else ""
    fm_desc = str(fm.get("description") or "").strip() if fm else ""

    wanted = name or fm_name
    problem = _validate_name(wanted)
    if problem is None and wanted != wanted.lower():
        problem = "Use lowercase letters, numbers and hyphens."
    if problem is None and fm is not None and fm_name != wanted:
        problem = f"The name field says '{fm_name or '(empty)'}' but the skill is named '{wanted}'."
    if problem is None and wanted != editing:
        find_scope, project_ctx = ("project", project) if scope == "project" and project else ("global", None)
        if scope == "project" and not project:
            problem = "Pick a project for a project skill."
        elif scope == "project" and sv.project_skills_dir(project) is None:
            problem = f"Project '{project}' not found."
        else:
            with sv.project_lookup(project_ctx):
                if _find_skill(wanted, scope=find_scope):
                    problem = f"A skill named '{wanted}' already exists."
    checks.append(_check("name", "error", problem) if problem
                  else _check("name", "ok", f"'{wanted}' is a good name."))

    if not fm_desc:
        checks.append(_check("description", "error", "The description is empty."))
    else:
        budget = _description_budget_error(content)
        limit = get_skill_desc_limit()
        checks.append(_check("description", "error", budget) if budget else _check(
            "description", "ok", f"{len(fm_desc)} characters, within the {limit} the skill index shows."))

    checks.append(_check("body", "ok", "The skill has instructions.") if body.strip()
                  else _check("body", "error", "There is nothing after the front matter."))
    size = len(content)
    checks.append(_check("size", "error",
                         f"{size:,} characters; the limit is {MAX_SKILL_CONTENT_CHARS:,}.")
                  if size > MAX_SKILL_CONTENT_CHARS
                  else _check("size", "ok", f"{size:,} of {MAX_SKILL_CONTENT_CHARS:,} characters."))
    return {"ok": all(c["status"] != "error" for c in checks), "name": fm_name,
            "description": fm_desc, "checks": checks}


USER_WHY_NEW = "Written by the user in the dashboard."


def create_skill(name: str, content: str, category: Optional[str], scope: Optional[str],
                 project: Optional[str]) -> dict[str, Any]:
    from tools.skill_manager_tool import _create_skill
    if scope == "project":
        if not project:
            raise HTTPException(status_code=400, detail="Pick a project for a project skill.")
        if sv.project_skills_dir(project) is None:
            raise HTTPException(status_code=404, detail=f"Project '{project}' not found.")
        with sv.project_lookup(project):
            return _create_skill(name, content, category or None, why_new=USER_WHY_NEW, scope="project")
    return _create_skill(name, content, category or None, why_new=USER_WHY_NEW, scope="global")


def edit_skill(name: str, content: str, project: Optional[str]) -> dict[str, Any]:
    from tools.skill_manager_tool import _edit_skill, _lookup_scope
    if not project:
        return _edit_skill(name, content)
    if sv.project_skills_dir(project) is None:
        raise HTTPException(status_code=404, detail=f"Project '{project}' not found.")
    token = _lookup_scope.set("project")
    try:
        with sv.project_lookup(project):
            return _edit_skill(name, content)
    finally:
        _lookup_scope.reset(token)


BUNDLED_REFUSAL = "This skill came with Talaria. Turn it off instead."
EXTERNAL_REFUSAL = ("This skill lives in a shared folder that is read-only here. "
                    "Turn it off instead, or remove it from the shared folder.")


def _forget(name: str) -> None:
    """Drop ``name`` from skills.disabled and the imported manifest; clear the prompt cache."""
    from hermes_cli.config import load_config
    from hermes_cli.skills_config import get_disabled_skills, save_disabled_skills
    config = load_config()
    disabled = get_disabled_skills(config)
    if name in disabled:
        disabled.discard(name)
        save_disabled_skills(config, disabled)
    imported = sv.read_imported()
    if name in imported:
        del imported[name]
        sv.write_imported(imported)
    from hermes_cli.web_routers.skills import _clear_skills_prompt_cache
    _clear_skills_prompt_cache()


def delete_skill(name: str) -> dict[str, Any]:
    """Remove an agent-made, imported or hub skill; ``{name}`` on success."""
    from tools.skill_manager_tool import _delete_skill
    loc = sv.locate(name, None)
    sets = sv.provenance_sets()
    shown = name
    prov = sv.classify(shown, sets)
    if prov == "bundled":
        raise HTTPException(status_code=409, detail=BUNDLED_REFUSAL)
    if prov == "external":
        raise HTTPException(status_code=409, detail=EXTERNAL_REFUSAL)
    if prov == "hub":
        from tools.skills_hub_install import hub_install_lock, uninstall_skill
        with hub_install_lock():
            ok, msg = uninstall_skill(shown)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
    else:
        result = _delete_skill(name)
        if not result.get("success"):
            raise HTTPException(status_code=400, detail=result.get("error", "Could not delete the skill."))
    _forget(shown)
    return {"ok": True, "name": shown, "_dir": str(loc["dir"])}
