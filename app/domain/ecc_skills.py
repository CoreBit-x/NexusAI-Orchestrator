from pathlib import Path

_ALLOWED_DIRS = ("agents", "skills")
_TRUNCATION_SUFFIX = "\n\n[... skill truncated to fit context budget ...]"


def _strip_yaml_frontmatter(markdown: str) -> str:
    text = markdown.replace("\r\n", "\n")
    if text.startswith("---\n"):
        parts = text.split("\n---\n", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return text.strip()


def _truncate_cleanly(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    usable = max(0, budget - len(_TRUNCATION_SUFFIX))
    chunk = text[:usable]
    split_at = chunk.rfind("\n\n")
    if split_at < usable // 2:
        split_at = chunk.rfind("\n")
    if split_at > 0:
        chunk = chunk[:split_at]
    return f"{chunk.rstrip()}{_TRUNCATION_SUFFIX}"


class ECCInstructionLoader:
    """Loads Markdown roles/skills from a local affaan-m/ECC clone with mtime caching."""

    def __init__(self, ecc_root: str | None, max_total_chars: int = 8000) -> None:
        self._root = Path(ecc_root).resolve() if ecc_root else None
        self._max_total_chars = max_total_chars
        self._cache: dict[Path, tuple[int, int, str]] = {}

    def _read_cached(self, target: Path) -> str:
        stat = target.stat()
        cached = self._cache.get(target)
        if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]

        cleaned = _strip_yaml_frontmatter(target.read_text(encoding="utf-8"))
        self._cache[target] = (stat.st_mtime_ns, stat.st_size, cleaned)
        return cleaned

    def load(self, relative_paths: list[str]) -> str:
        if not relative_paths:
            return ""
        if self._root is None or not self._root.is_dir():
            raise ValueError("ECC_REPO_PATH is not configured or does not exist.")

        allowed_roots = tuple((self._root / folder).resolve() for folder in _ALLOWED_DIRS)
        sections: list[str] = []
        remaining = self._max_total_chars

        for raw_rel in relative_paths:
            normalized = raw_rel.strip().lstrip("/").replace("\\", "/")
            if not normalized.endswith(".md"):
                raise ValueError(f"Only Markdown files under agents/ or skills/ are allowed: {raw_rel}")

            target = (self._root / normalized).resolve()
            if not any(target.is_relative_to(base) for base in allowed_roots) or not target.is_file():
                raise ValueError(f"ECC instruction file not found under agents/ or skills/: {raw_rel}")

            if remaining <= 0:
                break

            header = f"## Reference: {normalized}\n"
            body_budget = remaining - len(header) - 2
            if body_budget <= 0:
                break

            body = _truncate_cleanly(self._read_cached(target), body_budget)
            block = f"{header}{body}"
            sections.append(block)
            remaining -= len(block) + 2

        return "\n\n".join(sections)
