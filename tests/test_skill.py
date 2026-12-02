"""The examples of the agent skill (plugins/edsger/skills/edsger/SKILL.md) are run, so that
the skill stays in line with the API."""

import re
from pathlib import Path

import pytest

SKILL = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "edsger"
    / "skills"
    / "edsger"
    / "SKILL.md"
)


@pytest.mark.skipif(not SKILL.exists(), reason="the skill is not in the sdist")
def test_skill_examples():
    text = SKILL.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) > 5
    namespace: dict = {}
    for block in blocks:
        exec(compile(block, str(SKILL), "exec"), namespace)


def test_skill_front_matter():
    if not SKILL.exists():
        pytest.skip("the skill is not in the sdist")
    text = SKILL.read_text(encoding="utf-8")
    front = re.match(
        r"---\nname: (\S+)\ndescription: (.+?)\n---\n", text, flags=re.DOTALL
    )
    assert front is not None
    name, description = front.groups()
    assert name == SKILL.parent.name
    assert len(description) <= 1024
