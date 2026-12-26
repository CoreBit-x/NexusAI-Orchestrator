import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app.domain.ecc_skills import ECCInstructionLoader


def _write_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "bad_path",
    [
        ".env.example",
        "scripts/install.sh",
        "agents/not-markdown.txt",
        "skills/../.env.example",
        "agents\\..\\secrets.md",
        "../outside.md",
        "/etc/passwd",
    ],
)
def test_blocks_paths_outside_agents_and_skills(tmp_path: Path, bad_path: str) -> None:
    _write_file(tmp_path / ".env.example", "SECRET=1")
    _write_file(tmp_path / "scripts" / "install.sh", "echo hi")
    _write_file(tmp_path / "agents" / "not-markdown.txt", "plain")
    _write_file(tmp_path / "secrets.md", "secret")
    _write_file(tmp_path.parent / "outside.md", "outside")

    loader = ECCInstructionLoader(str(tmp_path))
    with pytest.raises(ValueError):
        loader.load([bad_path])


def test_blocks_symlink_escaping_repo_root(tmp_path: Path) -> None:
    outside = _write_file(tmp_path.parent / "secret_note.md", "secret")
    link = tmp_path / "agents" / "escape.md"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)

    loader = ECCInstructionLoader(str(tmp_path))
    with pytest.raises(ValueError):
        loader.load(["agents/escape.md"])


def test_empty_input_and_missing_root_handling(tmp_path: Path) -> None:
    assert ECCInstructionLoader(None).load([]) == ""

    with pytest.raises(ValueError, match="ECC_REPO_PATH"):
        ECCInstructionLoader(None).load(["agents/python-reviewer.md"])

    with pytest.raises(ValueError, match="ECC_REPO_PATH"):
        ECCInstructionLoader(str(tmp_path / "does-not-exist")).load(["agents/python-reviewer.md"])


def test_cache_reuses_content_and_invalidates_on_mtime_ns_change(tmp_path: Path) -> None:
    skill = _write_file(tmp_path / "skills" / "python" / "SKILL.md", "Version 1\n")
    loader = ECCInstructionLoader(str(tmp_path))

    read_calls = 0
    original_read_text = Path.read_text

    def counting_read_text(self: Path, *args: object, **kwargs: object) -> str:
        nonlocal read_calls
        read_calls += 1
        return original_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(Path, "read_text", counting_read_text):
        first = loader.load(["skills/python/SKILL.md"])
        second = loader.load(["skills/python/SKILL.md"])
        assert first == second
        assert read_calls == 1

        # Меняем только mtime_ns при той же длине строки ("Version 1" -> "Version 2").
        skill.write_text("Version 2\n", encoding="utf-8")
        stat = skill.stat()
        os.utime(skill, ns=(stat.st_atime_ns, stat.st_mtime_ns + 500_000))

        third = loader.load(["skills/python/SKILL.md"])
        assert "Version 2" in third
        assert read_calls == 2


def test_truncates_cleanly_at_paragraph_and_line_boundaries(tmp_path: Path) -> None:
    suffix_len = len("\n\n[... skill truncated to fit context budget ...]")

    para_one = "First complete paragraph with guidance."
    para_two = "Second paragraph that should not be cut mid-word at all. " * 3
    _write_file(tmp_path / "skills" / "review" / "SKILL.md", f"{para_one}\n\n{para_two}")

    header = "## Reference: skills/review/SKILL.md\n"
    para_budget = len(header) + 2 + suffix_len + len(para_one) + 15
    result = ECCInstructionLoader(str(tmp_path), max_total_chars=para_budget).load(
        ["skills/review/SKILL.md"]
    )
    assert para_one in result
    assert "Second paragraph" not in result
    assert "[... skill truncated to fit context budget ...]" in result

    line_one = "Line one rule with enough length."
    line_two = "Line two rule that exceeds the budget. " * 3
    _write_file(tmp_path / "skills" / "lines" / "SKILL.md", f"{line_one}\n{line_two}")
    line_header = "## Reference: skills/lines/SKILL.md\n"
    line_budget = len(line_header) + 2 + suffix_len + len(line_one) + 10
    line_result = ECCInstructionLoader(str(tmp_path), max_total_chars=line_budget).load(
        ["skills/lines/SKILL.md"]
    )
    assert line_one in line_result
    assert "Line two" not in line_result


