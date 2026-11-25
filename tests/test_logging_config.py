import logging
import sys

import pytest

import src.logging_config as lc


@pytest.fixture(autouse=True)
def clean_root():
    """Leave the root logger as pytest expects it."""
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    for h in [h for h in root.handlers if getattr(h, lc._MARK, False)]:
        root.removeHandler(h)
        h.close()
    root.handlers[:] = saved
    root.setLevel(level)


def _flush():
    for h in logging.getLogger().handlers:
        h.flush()


def test_creates_organised_files_and_levels(tmp_path):
    lc.setup_logging("unit", level="INFO", log_dir=str(tmp_path), console=False)
    log = logging.getLogger("src.demo")
    log.debug("hidden debug")
    log.info("shown info")
    log.warning("shown warning")
    log.error("shown error")
    _flush()
    main = (tmp_path / "unit.log").read_text(encoding="utf-8")
    errs = (tmp_path / "unit.errors.log").read_text(encoding="utf-8")
    assert "shown info" in main and "shown warning" in main and "hidden debug" not in main
    assert "shown info" not in errs and "shown warning" in errs and "shown error" in errs


def test_format_has_timestamp_level_module_function_line(tmp_path):
    lc.setup_logging("fmt", level="INFO", log_dir=str(tmp_path), console=False)
    logging.getLogger("src.demo").info("hello")
    _flush()
    line = (tmp_path / "fmt.log").read_text(encoding="utf-8").splitlines()[-1]
    assert line.count(" | ") == 3 and "INFO" in line and "src.demo.test_format_has_timestamp_level_module_function_line:" in line
    assert line[:4].isdigit() and line.endswith("hello")


def test_setup_is_idempotent(tmp_path):
    for _ in range(3):
        lc.setup_logging("idem", level="INFO", log_dir=str(tmp_path), console=True)
    ours = [h for h in logging.getLogger().handlers if getattr(h, lc._MARK, False)]
    assert len(ours) == 3  # main file, errors file, console: no duplicates


def test_levels_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTOREVIVE_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("PHOTOREVIVE_LOG_CONSOLE", "0")
    lc.setup_logging("env", log_dir=str(tmp_path))
    logging.getLogger("src.demo").debug("debug now visible")
    _flush()
    assert "debug now visible" in (tmp_path / "env.log").read_text(encoding="utf-8")
    assert not any(isinstance(h, logging.StreamHandler) and not hasattr(h, "baseFilename")
                   for h in logging.getLogger().handlers if getattr(h, lc._MARK, False))


def test_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTOREVIVE_LOG_MAX_MB", "0.001")  # clamped to 1 KB
    monkeypatch.setenv("PHOTOREVIVE_LOG_BACKUPS", "2")
    lc.setup_logging("rot", level="INFO", log_dir=str(tmp_path), console=False)
    log = logging.getLogger("src.demo")
    for i in range(200):
        log.info("line %d %s", i, "x" * 50)
    _flush()
    files = sorted(p.name for p in tmp_path.glob("rot.log*"))
    assert "rot.log" in files and "rot.log.1" in files and "rot.log.3" not in files


@pytest.mark.parametrize("raw,secret", [
    ("password=hunter2 done", "hunter2"),
    ("api_key: sk-abcdef123456", "sk-abcdef123456"),
    ("Authorization: Bearer abcdefghijkl123", "abcdefghijkl123"),
    ("login with token=abc.def.ghi ok", "abc.def.ghi"),
    ("db url postgres://admin:s3cr3t@host/db", "s3cr3t"),
    ("contact someone.private@example.com please", "someone.private"),
])
def test_redaction(raw, secret):
    out = lc.redact(raw)
    assert secret not in out and ("REDACTED" in out or "EMAIL" in out)


def test_redaction_leaves_normal_text():
    s = "epoch 3 loss 0.1234 kl 1.5 images 4500"
    assert lc.redact(s) == s


def test_secrets_and_tracebacks_never_reach_the_file(tmp_path):
    lc.setup_logging("sec", level="INFO", log_dir=str(tmp_path), console=False)
    log = logging.getLogger("src.demo")
    log.info("connecting with password=%s", "topsecret")
    try:
        raise ValueError("bad token=abc123def456")
    except ValueError:
        log.exception("failed")
    _flush()
    text = (tmp_path / "sec.log").read_text(encoding="utf-8")
    assert "topsecret" not in text and "abc123def456" not in text and "Traceback" in text


def test_home_directory_is_masked(tmp_path):
    from pathlib import Path
    assert str(Path.home()) not in lc.redact(f"loading {Path.home()}/data/file.png")


def test_excepthook_logs_and_chains(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(lc, "_original_excepthook", lambda *a: called.append(a))
    monkeypatch.setattr(lc, "_hook_installed", False)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    lc.setup_logging("hook", level="INFO", log_dir=str(tmp_path), console=False)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    _flush()
    assert called and "Uncaught exception" in (tmp_path / "hook.errors.log").read_text(encoding="utf-8")


def test_unwritable_dir_falls_back_to_console(tmp_path):
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("x")
    lc.setup_logging("bad", log_dir=str(blocker / "sub"), console=False)
    assert any(isinstance(h, logging.StreamHandler) for h in logging.getLogger().handlers if getattr(h, lc._MARK, False))


def test_log_duration_reraises_original(tmp_path):
    lc.setup_logging("dur", level="DEBUG", log_dir=str(tmp_path), console=False)
    log = logging.getLogger("src.demo")
    with lc.log_duration(log, "ok step"):
        pass
    with pytest.raises(KeyError):
        with lc.log_duration(log, "bad step"):
            raise KeyError("k")
    _flush()
    text = (tmp_path / "dur.log").read_text(encoding="utf-8")
    assert "ok step: finished" in text and "bad step: failed" in text
