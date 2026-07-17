from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_no_duplicate_root_readme() -> None:
    assert (ROOT / "README.md").is_file()
    assert not (ROOT / "README_DAS_EGO_HUG_GENERIC_GITHUB.md").exists()


def test_model_assets_are_not_present() -> None:
    forbidden = {".pt", ".pth", ".ckpt", ".safetensors", ".mcap"}
    assert not [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden
    ]


def test_tools_package_exists() -> None:
    assert (ROOT / "tools" / "__init__.py").is_file()
    assert (ROOT / "tools" / "_common.py").is_file()
