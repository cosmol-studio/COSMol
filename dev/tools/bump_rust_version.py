#!/usr/bin/env python3
"""Set the COSMol Rust release version, or print the verified current version.

From the repository root, use Python 3.11 or newer:
    python dev/tools/bump_rust_version.py 0.1.0-rc.1 --dry-run
    python dev/tools/bump_rust_version.py 0.1.0-rc.1
    python dev/tools/bump_rust_version.py --check

Commit the changes before dispatching the Linux build. Select create_draft
to stage a release for that commit. The workflow supplies the v prefix.
"""

import argparse
import difflib
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "cosmol_rs"
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = re.compile(rf"{NUMBER}\.{NUMBER}\.{NUMBER}(?:-(?:rc|dev|alpha|beta)\.{NUMBER})?")
MEMBERS = {"cli": "cosmol_rs", "model": "cosmol-dock-model", "utils": "cosmol-dock-utils"}
BEGIN, END = "<!-- linux-release:start -->", "<!-- linux-release:end -->"


def replace_once(text, pattern, old, new):
    matches = list(re.finditer(pattern, text, re.MULTILINE))
    if len(matches) != 1 or matches[0][1] != old:
        raise ValueError(f"expected one matching {old} version for {pattern}")
    start, end = matches[0].span(1)
    return text[:start] + new + text[end:]


def prepare(root, target=None):
    files = ["Cargo.toml", "Cargo.lock", "README.md", "../README.md", *(f"{m}/Cargo.toml" for m in MEMBERS)]
    original = {f: (root / f).read_text(encoding="utf-8") for f in files}
    old = tomllib.loads(original["Cargo.toml"])["workspace"]["package"]["version"]
    new = old if target is None else target
    if not VERSION.fullmatch(new):
        raise ValueError("expected X.Y.Z or X.Y.Z-{alpha,beta,rc,dev}.N without a v prefix")

    result = original.copy()
    result["Cargo.toml"] = replace_once(original["Cargo.toml"], r'^version = "([^"]+)"', old, new)
    for member, name in MEMBERS.items():
        path = f"{member}/Cargo.toml"
        manifest = tomllib.loads(original[path])
        if manifest["package"]["name"] != name or manifest["package"]["version"] != {"workspace": True}:
            raise ValueError(f"{path} must inherit the workspace version")
        for dep, spec in manifest.get("dependencies", {}).items():
            if dep in MEMBERS.values():
                result[path] = replace_once(
                    result[path], rf'^{re.escape(dep)} = \{{ version = "([^"]+)"', old, new
                )
        # Touch only the three local packages, keeping registry resolutions unchanged.
        result["Cargo.lock"] = replace_once(
            result["Cargo.lock"], rf'^\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"',
            old, new,
        )

    for name in ("README.md", "../README.md"):
        before, install = original[name].split(BEGIN)
        install, after = install.split(END)
        install = replace_once(install, r'^\./cosmol -V \| grep -Fx "cosmol ([^"]+)"$', old, new)
        arches = ["$(uname -m)"]
        if name == "README.md":
            arches.extend(["x86_64", "aarch64"])
        assets = ["SHA256SUMS"] + [f"cosmol-v{old}-linux-{arch}.tar.gz" for arch in arches]
        for asset in assets:
            link = f"/releases/download/v{old}/{asset}"
            if install.count(link) != 1:
                raise ValueError(f"check the {asset} download link in {name}")
            install = install.replace(link, link.replace(f"v{old}", f"v{new}"))
        result[name] = before + BEGIN + install + END + after
    return new, original, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", help="e.g. 0.1.0-rc.1 or 0.1.0")
    parser.add_argument("--dry-run", action="store_true", help="preview the complete diff")
    parser.add_argument("--check", action="store_true", help="verify and print the current version")
    args = parser.parse_args()
    if args.check and (args.version or args.dry_run):
        parser.error("--check cannot be combined with a version or --dry-run")
    if not args.check and args.version is None:
        parser.error("use --check or supply a version with optional --dry-run")
    try:
        version, original, updates = prepare(ROOT, args.version)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.check:
        print(version)
        return
    for path, text in updates.items():
        if original[path] == text:
            continue
        label = "README.md" if path == "../README.md" else f"cosmol_rs/{path}"
        if args.dry_run:
            print("".join(difflib.unified_diff(
                original[path].splitlines(True), text.splitlines(True), label, label
            )), end="")
        else:
            (ROOT / path).write_text(text, encoding="utf-8")
            print(f"Updated {label}")


if __name__ == "__main__":
    main()
