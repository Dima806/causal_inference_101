"""Typed configuration, loaded and validated from ``config/settings.yaml``.

Everything tunable in the project lives in the YAML and is read through here,
so notebooks, the app, and tests never hardcode effect sizes, confounding
strengths, sample sizes, or seeds.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
DATA_DIR = PROJECT_ROOT / "outputs" / "data"


class MedicalScenario(BaseModel):
    """Simpson's-paradox scenario: severity confounds treatment and recovery."""

    n: int = 4000
    p_severe: float = 0.5
    t_intercept: float = -0.8
    confounding: float = 2.2
    y_intercept: float = 0.4
    effect: float = 1.0
    severity_penalty: float = -2.5


class MarketingScenario(BaseModel):
    """Self-selection scenario: a continuous confounder lifts treatment and outcome."""

    n: int = 4000
    t_intercept: float = -0.3
    confounding: float = 1.5
    y_intercept: float = -0.2
    effect: float = 0.8
    engagement_on_outcome: float = 1.8


class ColliderScenario(BaseModel):
    """Collider scenario: randomized treatment, no true effect, a common-effect trap."""

    n: int = 4000
    p_treat: float = 0.5
    y_intercept: float = 0.0
    effect: float = 0.0
    k_intercept: float = -1.0
    k_treat: float = 2.5
    k_outcome: float = 2.5


class Scenarios(BaseModel):
    medical: MedicalScenario = Field(default_factory=MedicalScenario)
    marketing: MarketingScenario = Field(default_factory=MarketingScenario)
    collider: ColliderScenario = Field(default_factory=ColliderScenario)


class IPWConfig(BaseModel):
    stabilized: bool = True
    clip: float = 0.01


class SweepConfig(BaseModel):
    confounding_grid: list[float] = Field(
        default_factory=lambda: [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    )


class Settings(BaseSettings):
    """Top-level settings, sourced from ``config/settings.yaml``."""

    model_config = SettingsConfigDict(yaml_file=str(DEFAULT_SETTINGS_PATH))

    seed: int = 20240501
    n: int = 4000
    scenarios: Scenarios = Field(default_factory=Scenarios)
    ipw: IPWConfig = Field(default_factory=IPWConfig)
    sweep: SweepConfig = Field(default_factory=SweepConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # YAML is the single source of truth; init kwargs may override it in tests.
        return (init_settings, YamlConfigSettingsSource(settings_cls))


def load_settings() -> Settings:
    """Load and validate the project settings from ``config/settings.yaml``."""
    return Settings()


def ensure_output_dirs() -> None:
    """Create the figure/data output directories if they do not yet exist."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
