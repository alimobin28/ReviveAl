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


# This function hides private data in log text.
# It searches for passwords, tokens, web login details and email addresses.
# It replaces them with safe placeholder text.
# It also replaces the user's home folder path with a short symbol.
def redact(text: str) -> str:
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    home = str(Path.home())
    if home and len(home) > 3:
        text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    return text


class RedactingFormatter(logging.Formatter):
    # This method formats each log record safely.
    # If the logger name is `__main__`, it replaces it with the real module name.
    # It uses the normal Python formatter to create the full message.
    # It then passes the message through `redact` before returning it.
    def format(self, record: logging.LogRecord) -> str:
        if record.name == "__main__":  # show the real module for `python -m pkg.mod` and `python script.py` runs
            record.name = _main_module_name()
        return redact(super().format(record))


# This helper finds the real name of the running program.
# It first checks the module information of the main program.
# If that is missing, it uses the script file name.
# It adds the `scripts.` prefix when that file is in the scripts folder.
def _main_module_name() -> str:
    main = sys.modules.get("__main__")
    spec = getattr(main, "__spec__", None)
    if spec is not None and spec.name:
        return spec.name
    argv0 = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "__main__"
    return f"scripts.{argv0}" if (ROOT / "scripts" / f"{argv0}.py").exists() else argv0


_config_problem: Optional[str] = None


# This helper reads the logging settings from the config file.
# It opens `base.yaml` and returns only its logging section.
# If reading fails, it returns an empty dictionary instead of stopping.
# It remembers the problem so it can be reported later.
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


# This helper converts a log level into its number.
# It accepts a number or a text name such as INFO.
# It ignores extra spaces and letter case in text names.
# If the value is not valid, it returns the default level.
def _level(value, default="INFO") -> int:
    if isinstance(value, int):
        return value
    lvl = logging.getLevelName(str(value).strip().upper()) if value else None
    return lvl if isinstance(lvl, int) else logging.getLevelName(default)


# This function decides the final logging settings.
# It starts with defaults and then applies the YAML file.
# Environment variables override those, and function arguments have the highest priority.
# It also converts values such as levels, file size and folder path into usable forms.
def resolve_settings(level=None, log_dir=None, console=None) -> dict:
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


# This helper makes a safe log file name.
# It replaces unsupported characters with underscores.
# It removes dots and underscores from the start and end.
# If nothing remains, it uses the name `app`.
def _safe_name(component: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", component).strip("._") or "app"


# This small helper marks a log handler as created by this project.
# It adds a special attribute to the handler.
# Later, setup can find and replace only these handlers.
# It returns the same handler so it can be used directly.
def _tag(handler: logging.Handler) -> logging.Handler:
    setattr(handler, _MARK, True)
    return handler


# This function sets up logging for a program.
# It creates rotating files for general logs and for warnings and errors.
# It can also add console output, and it keeps working if log files cannot be created.
# It replaces its old handlers, quietens other libraries and installs the error hook.
def setup_logging(component: str = "app", level=None, log_dir=None, console=None) -> logging.Logger:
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


# This function sets up logging for unexpected crashes.
# It checks whether the custom hook is already installed.
# If not, it replaces Python's exception hook with a new one.
# This ensures it is installed only once.
def _install_excepthook() -> None:
    global _hook_installed
    if _hook_installed:
        return

    # This function runs when an error is not caught.
    # For a keyboard interrupt, it writes a warning.
    # For other errors, it writes a critical log with the full error trace.
    # It then calls the original Python hook, so normal behavior continues.
    def hook(exc_type, exc, tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            logging.getLogger("uncaught").critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        else:
            logging.getLogger("uncaught").warning("Interrupted by user")
        _original_excepthook(exc_type, exc, tb)

    sys.excepthook = hook
    _hook_installed = True


# This function writes one log line when a program starts.
# It records the Python version and component name.
# It tries to add the PyTorch version and the device being used.
# It also adds any extra settings passed by the caller.
def log_startup(logger: logging.Logger, component: str, **context) -> None:
    parts = [f"python={sys.version.split()[0]}"]
    try:
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        parts += [f"torch={torch.__version__}", f"device={dev}"]
    except Exception as exc:
        parts.append(f"torch=unavailable({type(exc).__name__})")
    parts += [f"{k}={v}" for k, v in context.items()]
    logger.info("Starting %s | %s", component, " ".join(parts), stacklevel=2)


# This context manager measures how long a block of work takes.
# It logs a debug message when the work starts.
# When the work succeeds, it logs the time taken.
# If it fails, it logs the error and time, then raises the same error again.
@contextlib.contextmanager
def log_duration(logger: logging.Logger, what: str, level: int = logging.INFO) -> Iterator[None]:
    t0 = time.time()
    logger.debug("%s: started", what)
    try:
        yield
    except Exception:
        logger.exception("%s: failed after %.1fs", what, time.time() - t0)
        raise
    logger.log(level, "%s: finished in %.1fs", what, time.time() - t0)
