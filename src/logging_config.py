"""Central logging configuration. Entry points (scripts, training scripts, the Streamlit app) call
``setup_logging(component)`` once; every other module only does ``logger = logging.getLogger(__name__)``.

What it sets up
  logs/<component>.log          all records at the configured level, size-rotated
  logs/<component>.errors.log   WARNING and above only, size-rotated
  console (stdout)              same format, optional
  third-party loggers (PIL, matplotlib, ...) are held at WARNING; Python warnings are routed into the log;
  uncaught exceptions are logged at CRITICAL with their traceback and then handed to the original hook.

Settings, highest priority first: arguments, environment variables, the ``logging:`` section of
configs/base.yaml, defaults.
  PHOTOREVIVE_LOG_LEVEL          file level (DEBUG, INFO, WARNING, ERROR, CRITICAL)    default INFO
  PHOTOREVIVE_LOG_CONSOLE_LEVEL  console level                                           default = file level
  PHOTOREVIVE_LOG_DIR            log folder (relative paths are inside the repo)         default logs
  PHOTOREVIVE_LOG_MAX_MB         rotate when a file reaches this size                    default 5
  PHOTOREVIVE_LOG_BACKUPS        rotated files to keep                                   default 5
  PHOTOREVIVE_LOG_CONSOLE        1 or 0                                                  default 1

Privacy: every formatted line (including tracebacks) is scrubbed before it is written: values of password /
token / api key / secret / authorization style keys, credentials inside URLs, e-mail addresses and the user's
home directory are replaced. Do not log uploaded file names or image content; log sizes and formats instead.

One process per log file: several processes writing the same rotating file break rotation on Windows, so
entry points that can run side by side pass a distinguishing component name (for example ``train_vae1``).
"""
import contextlib
import logging
import logging.handlers
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Iterator, Optional

ROOT = Path(__file__).resolve().parent.parent
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s.%(funcName)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULTS = {"level": "INFO", "console_level": None, "dir": "logs", "max_mb": 5, "backups": 5, "console": True,
            "third_party_level": "WARNING"}
NOISY_LOGGERS = ("PIL", "matplotlib", "urllib3", "asyncio", "numba", "tornado", "watchdog", "fsspec", "h5py",
                 "torch", "streamlit", "filelock")
_MARK = "_photorevive_handler"
_lock = threading.Lock()

_SENSITIVE_KEY = r"(?:pass(?:word|wd)?|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|authorization|bearer|credentials?)"
_REDACTIONS = [
    (re.compile(rf"(?i)(\b\w*{_SENSITIVE_KEY}\w*\b)(\s*[=:]\s*)((?:bearer|basic)\s+\S+|\"[^\"]*\"|'[^']*'|[^\s,;&]+)"), r"\1\2[REDACTED]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 [REDACTED]"),
    (re.compile(r"(?i)(://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
]


def redact(text: str) -> str:
    """Mask secrets, e-mail addresses and the home directory in a log line."""
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    home = str(Path.home())
    if home and len(home) > 3:
        text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    return text


class RedactingFormatter(logging.Formatter):
    """Formats like logging.Formatter, then scrubs the whole result (message and traceback)."""

    def format(self, record: logging.LogRecord) -> str:
        if record.name == "__main__":  # show the real module for `python -m pkg.mod` and `python script.py` runs
            record.name = _main_module_name()
        return redact(super().format(record))


def _main_module_name() -> str:
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    if spec is not None and spec.name:
        return spec.name
    argv0 = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "__main__"
    return f"scripts.{argv0}" if (ROOT / "scripts" / f"{argv0}.py").exists() else argv0


_config_problem: Optional[str] = None


def _read_yaml_section() -> dict:
    global _config_problem
    try:
        import yaml
        with open(ROOT / "configs" / "base.yaml", "r", encoding="utf-8") as f:
            _config_problem = None
            return (yaml.safe_load(f) or {}).get("logging", {}) or {}
    except Exception as exc:  # config problems must never stop logging from starting; reported by setup_logging
        _config_problem = f"{type(exc).__name__}: {exc}"
        return {}


def _level(value, default="INFO") -> int:
    if isinstance(value, int):
        return value
    lvl = logging.getLevelName(str(value).strip().upper()) if value else None
    return lvl if isinstance(lvl, int) else logging.getLevelName(default)


def resolve_settings(level=None, log_dir=None, console=None) -> dict:
    """Merge defaults, configs/base.yaml, environment variables and arguments."""
    s = dict(DEFAULTS)
    s.update(_read_yaml_section())
    env = os.environ
    for key, var in (("level", "PHOTOREVIVE_LOG_LEVEL"), ("console_level", "PHOTOREVIVE_LOG_CONSOLE_LEVEL"),
                     ("dir", "PHOTOREVIVE_LOG_DIR"), ("max_mb", "PHOTOREVIVE_LOG_MAX_MB"),
                     ("backups", "PHOTOREVIVE_LOG_BACKUPS"), ("console", "PHOTOREVIVE_LOG_CONSOLE")):
        if env.get(var) not in (None, ""):
            s[key] = env[var]
    if level is not None:
        s["level"] = level
    if log_dir is not None:
        s["dir"] = log_dir
    if console is not None:
        s["console"] = console
    s["console"] = str(s["console"]).strip().lower() not in ("0", "false", "no", "off")
    s["file_level"] = _level(s["level"])
    s["console_lvl"] = _level(s["console_level"], s["level"]) if s["console_level"] else s["file_level"]
    s["max_bytes"] = max(int(float(s["max_mb"]) * 1024 * 1024), 1024)
    s["backups"] = max(int(s["backups"]), 0)
    path = Path(s["dir"])
    s["path"] = path if path.is_absolute() else ROOT / path
    return s


def _safe_name(component: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", component).strip("._") or "app"


def _tag(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _MARK, True)
    return handler


def setup_logging(component: str = "app", level=None, log_dir=None, console=None) -> logging.Logger:
    """Configure logging for this process. Safe to call again (Streamlit reruns, tests): it replaces the
    handlers it installed earlier instead of adding duplicates. Returns the root logger."""
    s = resolve_settings(level, log_dir, console)
    name = _safe_name(component)
    fmt = RedactingFormatter(LOG_FORMAT, DATE_FORMAT)
    with _lock:
        root = logging.getLogger()
        for h in [h for h in root.handlers if getattr(h, _MARK, False)]:
            root.removeHandler(h)
            with contextlib.suppress(Exception):
                h.close()
        handlers = []
        try:
            s["path"].mkdir(parents=True, exist_ok=True)
            main = logging.handlers.RotatingFileHandler(s["path"] / f"{name}.log", maxBytes=s["max_bytes"],
                                                        backupCount=s["backups"], encoding="utf-8", delay=True)
            main.setLevel(s["file_level"])
            err = logging.handlers.RotatingFileHandler(s["path"] / f"{name}.errors.log", maxBytes=s["max_bytes"],
                                                       backupCount=s["backups"], encoding="utf-8", delay=True)
            err.setLevel(max(s["file_level"], logging.WARNING))
            handlers += [main, err]
        except OSError as exc:  # unwritable folder: keep running with console logging only
            print(f"WARNING: cannot create log files in {s['path']}: {exc}", file=sys.stderr)
        if s["console"] or not handlers:
            con = logging.StreamHandler(sys.stdout)
            con.setLevel(s["console_lvl"])
            handlers.append(con)
        for h in handlers:
            h.setFormatter(fmt)
            root.addHandler(_tag(h))
        root.setLevel(min(h.level for h in handlers))
        for noisy in NOISY_LOGGERS:
            logging.getLogger(noisy).setLevel(_level(s["third_party_level"], "WARNING"))
        logging.captureWarnings(True)
        _install_excepthook()
    if _config_problem:
        logging.getLogger(__name__).warning("Could not read the logging section of configs/base.yaml, using defaults (%s)", _config_problem)
    logging.getLogger(__name__).debug("Logging configured: component=%s dir=%s file_level=%s console=%s",
                                      name, s["path"], logging.getLevelName(s["file_level"]), s["console"])
    return root


_original_excepthook = sys.excepthook
_hook_installed = False


def _install_excepthook() -> None:
    """Log uncaught exceptions at CRITICAL, then run the previous hook so behaviour and exit code are unchanged."""
    global _hook_installed
    if _hook_installed:
        return

    def hook(exc_type, exc, tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            logging.getLogger("uncaught").critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        else:
            logging.getLogger("uncaught").warning("Interrupted by user")
        _original_excepthook(exc_type, exc, tb)

    sys.excepthook = hook
    _hook_installed = True


def log_startup(logger: logging.Logger, component: str, **context) -> None:
    """One INFO record describing the run: component, interpreter, torch and device, plus caller context."""
    parts = [f"python={sys.version.split()[0]}"]
    try:
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        parts += [f"torch={torch.__version__}", f"device={dev}"]
    except Exception as exc:
        parts.append(f"torch=unavailable({type(exc).__name__})")
    parts += [f"{k}={v}" for k, v in context.items()]
    logger.info("Starting %s | %s", component, " ".join(parts), stacklevel=2)


@contextlib.contextmanager
def log_duration(logger: logging.Logger, what: str, level: int = logging.INFO) -> Iterator[None]:
    """Log start (DEBUG) and finish with elapsed seconds; failures are logged at ERROR and re-raised unchanged."""
    t0 = time.time()
    logger.debug("%s: started", what)
    try:
        yield
    except Exception:
        logger.exception("%s: failed after %.1fs", what, time.time() - t0)
        raise
    logger.log(level, "%s: finished in %.1fs", what, time.time() - t0)
