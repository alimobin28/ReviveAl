"""Repository-wide checks that keep the logging rules from regressing."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("app/*.py"),
                ROOT / "Streamlit_Frontend.py"])
FILES = [f for f in FILES if "__pycache__" not in f.parts]

# Pure tensor math with no I/O and no decisions worth recording; logging inside would only add hot-path overhead.
NO_LOGGER_OK = {"src/train/losses.py"}
# The one print is the fallback for "log folder cannot be created", when logging itself is unavailable.
PRINT_OK = {"src/logging_config.py"}


def _rel(p):
    return p.relative_to(ROOT).as_posix()


def _tree(p):
    return ast.parse(p.read_text(encoding="utf-8"), filename=str(p))


def _has_code(tree):
    return any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in ast.walk(tree))


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_no_print_calls(path):
    if _rel(path) in PRINT_OK:
        return
    prints = [n.lineno for n in ast.walk(_tree(path)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"]
    assert not prints, f"print() at lines {prints}: use logging"


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_modules_with_code_define_a_logger(path):
    tree = _tree(path)
    if not _has_code(tree) or _rel(path) in NO_LOGGER_OK:
        return
    assert "getLogger" in path.read_text(encoding="utf-8"), "module has code but no logger"


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_entry_points_configure_logging(path):
    tree = _tree(path)
    has_main = any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    if path.name == "Streamlit_Frontend.py" or has_main:
        assert "setup_logging(" in path.read_text(encoding="utf-8"), "entry point does not call setup_logging"
    else:  # library modules must not configure logging themselves
        assert "setup_logging(" not in path.read_text(encoding="utf-8") or _rel(path) == "src/logging_config.py"


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_no_silent_exception_handlers(path):
    bad = []
    for n in ast.walk(_tree(path)):
        if isinstance(n, ast.ExceptHandler) and all(isinstance(b, ast.Pass) for b in n.body):
            bad.append(n.lineno)
    assert not bad, f"except block that only does `pass` at lines {bad}"


@pytest.mark.parametrize("path", [ROOT / "src/restoration_service.py", ROOT / "Streamlit_Frontend.py",
                                  *sorted(ROOT.glob("app/*.py"))], ids=_rel)
def test_upload_file_names_are_never_logged(path):
    leaks = []
    for n in ast.walk(_tree(path)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and getattr(n.func.value, "id", "") == "logger":
            for arg in n.args[1:]:
                for sub in ast.walk(arg):
                    if (isinstance(sub, ast.Name) and sub.id in {"name", "filename"}) or \
                       (isinstance(sub, ast.Attribute) and sub.attr in {"name", "filename"} and getattr(sub.value, "id", "") == "up"):
                        leaks.append(n.lineno)
    assert not leaks, f"logger call at lines {leaks} may log an uploaded file name"


def test_sensitive_words_not_logged_by_the_code():
    """No logger call message mentions credentials, so nothing sensitive is produced by our own statements."""
    words = ("password", "secret", "api_key", "apikey", "access_token", "credential")
    hits = []
    for p in FILES:
        for n in ast.walk(_tree(p)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and getattr(n.func.value, "id", "") == "logger" \
                    and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                if any(w in n.args[0].value.lower() for w in words):
                    hits.append((_rel(p), n.lineno))
    assert not hits, hits
