"""Plain-assert tests for the metric families and the skills. Run: python test_phase5.py

The agent runs with a scripted model that makes fixed tool calls, so no AWS is needed."""
import json
import re
import warnings

import yaml

import tools
from agent import SKILLS_DIR, build_agent, run_turn
from families import load_families
from test_phase4 import ScriptedModel

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")


class RecordingModel(ScriptedModel):
    """A scripted model that keeps the messages of its first call."""

    first_call: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.first_call:
            self.first_call.extend(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


# ---- metric families

def test_families_list_has_sheet_measures_dimensions_and_default_period():
    result = json.loads(tools.list_metric_families.func())
    assert result["ok"] and {f["name"] for f in result["families"]} >= {"Denials", "Charges"}
    for family in result["families"]:
        assert {"sheet", "measures", "dimensions", "default_period"} <= set(family)


def test_every_family_field_is_in_the_catalog_on_the_family_sheet():
    for family in load_families():
        for key in family["measures"] + family["dimensions"]:
            field = tools.CATALOG.get(key)
            assert field is not None, key
            assert family["sheet"] in field["sheets"], (family["name"], key)


# ---- skill files

def _skills():
    return sorted(p.parent for p in SKILLS_DIR.glob("*/SKILL.md"))


def test_each_skill_has_a_name_matching_its_folder_and_a_description():
    assert len(_skills()) >= 3
    for folder in _skills():
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        head = re.match(r"---\n(.*?)\n---\n", text, re.S)
        assert head, folder
        meta = yaml.safe_load(head.group(1))  # the loader that reads skills is strict about YAML
        assert meta["name"] == folder.name, folder
        assert len(meta["description"]) > 30, folder


def test_skills_name_no_ticket_numbers_and_no_field_keys_that_do_not_exist():
    for folder in _skills():
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        assert not re.search(r"\b[A-Z]{2,}-\d+\b", text), folder
        for tool_name in re.findall(r"\b(find_fields|describe_field|set_view|set_filters|get_data|metric_by|run_python|resolve_period|list_metric_families|search_values)\b", text):
            assert tool_name in {t.name for t in _all_tools()}, tool_name


def _all_tools():
    return [tools.find_fields, tools.describe_field, tools.set_view, tools.set_filters, tools.get_data, tools.metric_by,
            tools.run_python, tools.resolve_period, tools.list_metric_families, tools.search_values]


# ---- the agent with skills

def test_the_agent_can_read_skills_but_not_write_files():
    # The Bedrock model class, so the profile that removes the other built-in tools applies. Building it calls no AWS.
    names = set(build_agent().nodes["tools"].bound.tools_by_name)
    assert "read_file" in names and "list_metric_families" in names
    assert not names & {"write_file", "edit_file", "execute", "task", "ls", "glob", "grep"}


def test_the_bedrock_profile_keeps_read_file_visible():
    # The profile only applies to the Bedrock model, so a scripted model cannot show this going wrong:
    # hiding read_file there made the real model skip every skill.
    from agent import HIDDEN_TOOLS

    assert "read_file" not in HIDDEN_TOOLS and {"write_file", "task", "execute"} <= HIDDEN_TOOLS


def test_the_prompt_lists_the_skills_and_read_file_loads_one():
    model = RecordingModel(
        script=[
            [("read_file", {"file_path": "/skills/rcm-terms/SKILL.md"})],
            [("answer", {"message": "A negative write-off reverses an earlier one.", "kind": "answer"})],
        ],
        first_call=[],
    )
    agent = build_agent(model)
    event = run_turn(agent, "Why are some write-offs negative?", "t")
    prompt = "\n".join(str(m.content) for m in model.first_call)
    assert all(name in prompt for name in ("denial-analysis", "rcm-terms", "monthly-change"))
    read = [m.text for m in agent.get_state({"configurable": {"thread_id": "t"}}).values["messages"] if m.type == "tool" and m.name == "read_file"]
    assert "reverses an earlier one" in read[0] or "A negative write-off reverses" in read[0]
    assert event["status"] == "success"


def test_a_skill_path_outside_the_skills_folder_is_not_served():
    agent = build_agent(ScriptedModel(script=[
        [("read_file", {"file_path": "/skills/../agent.py"})],
        [("answer", {"message": "Could not read it.", "kind": "question"})],
    ]))
    run_turn(agent, "Read agent.py", "t")
    read = [m.text for m in agent.get_state({"configurable": {"thread_id": "t"}}).values["messages"] if m.type == "tool" and m.name == "read_file"]
    assert "SYSTEM_PROMPT" not in read[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
