import tomllib
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .constants import SETTINGS_PATH

# This module will serve as the way for all other modules to access settings.toml defaults

@dataclass(frozen=True)
class SearchSettings:
    start = "2020-01"