from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "quizzer"
APP_AUTHOR = "suncloudsmoon"

_config_dir = Path(user_config_dir(APP_NAME, APP_AUTHOR))
_data_dir = Path(user_data_dir(APP_NAME, APP_AUTHOR))


def config_dir() -> Path:
    _config_dir.mkdir(parents=True, exist_ok=True)
    return _config_dir


def config_file() -> Path:
    return config_dir() / "config.json"


def courses_dir() -> Path:
    d = _data_dir / "courses"
    d.mkdir(parents=True, exist_ok=True)
    return d


def progress_dir() -> Path:
    d = _data_dir / "progress"
    d.mkdir(parents=True, exist_ok=True)
    return d
