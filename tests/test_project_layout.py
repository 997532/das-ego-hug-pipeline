from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProjectLayoutTest(unittest.TestCase):
    def test_declared_packages_exist(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text()
        package_dirs = {
            "hug": "src",
            "hug.dataloader": "src/dataloader",
            "hug.models": "src/models",
            "hug.utils": "src/utils",
        }

        for package, relative_path in package_dirs.items():
            with self.subTest(package=package):
                declaration = f'{package} = "{relative_path}"'
                if "." in package:
                    declaration = f'"{package}" = "{relative_path}"'
                self.assertIn(declaration, pyproject)
                path = ROOT / relative_path
                self.assertTrue(path.is_dir(), path)
                self.assertTrue((path / "__init__.py").is_file(), path)

    def test_console_entry_points_resolve_to_functions(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text()
        scripts = dict(
            re.findall(r'^(hug-[\w-]+) = "hug\.cli:(\w+)"$', pyproject, re.MULTILINE)
        )
        tree = ast.parse((ROOT / "src" / "cli.py").read_text())
        functions = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }

        self.assertEqual(len(scripts), 5)
        for script, function in scripts.items():
            with self.subTest(script=script):
                self.assertIn(function, functions)

    def test_durable_documentation_exists(self) -> None:
        self.assertTrue((ROOT / "README.md").is_file())
        self.assertTrue(
            (ROOT / "docs" / "mcap_to_hug_pkl_updated.md").is_file()
        )


if __name__ == "__main__":
    unittest.main()
