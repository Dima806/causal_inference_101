"""Shared fixtures: validated settings and the three planted scenarios."""

from __future__ import annotations

import pytest

from src.config import Settings, load_settings
from src.scm.simulate import Dataset, build


@pytest.fixture(scope="session")
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="session")
def medical(settings: Settings) -> Dataset:
    return build("medical", settings=settings)


@pytest.fixture(scope="session")
def marketing(settings: Settings) -> Dataset:
    return build("marketing", settings=settings)


@pytest.fixture(scope="session")
def collider(settings: Settings) -> Dataset:
    return build("collider", settings=settings)
