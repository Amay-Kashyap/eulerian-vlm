from __future__ import annotations

from pathlib import Path

RENAMES = {
    ".ps1.txt": ".ps1",
    ".sh.txt": ".sh",
    ".js.txt": ".js",
    ".mjs.txt": ".mjs",
}


def restore_tree(root: Path) -> list[tuple[Path, Path]]:
    restored: list[tuple[Path, Path]] = []
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if not path.is_file():
            continue
        for encoded_suffix, real_suffix in RENAMES.items():
            if path.name.endswith(encoded_suffix):
                target = path.with_name(path.name[: -len(encoded_suffix)] + real_suffix)
                path.rename(target)
                restored.append((path, target))
                break
    return restored


def main() -> int:
    root = Path(__file__).resolve().parent
    restored = restore_tree(root)
    if not restored:
        print("No Gmail-safe placeholder files needed restoring.")
        return 0

    print("Restored files:")
    for _, target in restored:
        print(f"- {target.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
