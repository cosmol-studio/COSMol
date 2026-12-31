import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import bump_rust_version as bump


class ReleaseVersionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "cosmol_rs"
        self.current, self.original, _ = bump.prepare(bump.ROOT)
        self.write(self.original)

    def write(self, files):
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def test_rc_and_final(self):
        for version in ("2.3.4-rc.1", "2.3.4"):
            _, _, edited = bump.prepare(self.root, version)
            self.write(edited)
            self.assertEqual(bump.prepare(self.root)[0], version)
            for name in ("model/Cargo.toml", "cli/Cargo.toml"):
                deps = tomllib.loads(edited[name])["dependencies"]
                for package in set(deps) & set(bump.MEMBERS.values()):
                    self.assertEqual(deps[package]["version"], version)
            locked = tomllib.loads(edited["Cargo.lock"])["package"]
            self.assertEqual(
                {p["name"]: p["version"] for p in locked if p["name"] in bump.MEMBERS.values()},
                dict.fromkeys(bump.MEMBERS.values(), version),
            )
            for name in ("README.md", "../README.md"):
                readme = edited[name]
                self.assertIn(f'./cosmol -V | grep -Fx "cosmol {version}"', readme)
                self.assertIn(f"/download/v{version}/SHA256SUMS", readme)
                self.assertIn(f"/download/v{version}/cosmol-v{version}-linux-$(uname -m).tar.gz", readme)
            for arch in ("x86_64", "aarch64"):
                self.assertIn(f"/download/v{version}/cosmol-v{version}-linux-{arch}.tar.gz", edited["README.md"])
        self.assertEqual(bump.prepare(self.root, self.current)[2], self.original)

    def test_dry_run_leaves_files_untouched(self):
        with patch.object(bump, "ROOT", self.root), patch("sys.argv", ["bump", "2.3.4", "--dry-run"]), patch("builtins.print"):
            bump.main()
        self.assertEqual(bump.prepare(self.root)[1], self.original)

    def test_bad_version(self):
        for version in ("v0.1.0", "1.2", "1.2.0 rc1", "1.2.0-rc.01", "01.2.0", "1.2.3\n"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                bump.prepare(self.root, version)

    def test_drift_is_rejected(self):
        _, _, changed = bump.prepare(self.root, "22.33.44")
        for name in ("cli/Cargo.toml", "model/Cargo.toml", "Cargo.lock", "README.md", "../README.md"):
            self.write({name: changed[name]})
            with self.subTest(file=name), self.assertRaises(ValueError):
                bump.prepare(self.root)
            self.write({name: self.original[name]})
