"""Runtime settings, read once from environment variables.

Every path is relative to the project root unless given absolutely, so the
same settings work on a laptop, in CI and inside the Docker containers (where
the project root is /app and ./data is a mounted volume).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _path(name: str, default: str) -> Path:
    p = Path(os.environ.get(name, default)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: _path("WEARABOUT_DATA_DIR", "data"))

    # Catalog that the app serves recommendations from: "public" (downloaded,
    # labelled, reproducible) or "local" (your own catalog folder, never committed).
    catalog_source: str = field(default_factory=lambda: os.environ.get("CATALOG_SOURCE", "public"))
    local_catalog_dir: Path | None = field(
        default_factory=lambda: _path("LOCAL_CATALOG_DIR", "") if os.environ.get("LOCAL_CATALOG_DIR") else None
    )
    per_category: int = field(default_factory=lambda: _int("PUBLIC_PER_CATEGORY", 1600))

    detector_path: Path = field(default_factory=lambda: _path("DETECTOR_PATH", "models/detector/best.onnx"))
    det_conf: float = field(default_factory=lambda: _float("DETECTOR_CONF", 0.35))
    det_iou: float = field(default_factory=lambda: _float("DETECTOR_IOU", 0.45))

    mlflow_uri: str = field(default_factory=lambda: os.environ.get("MLFLOW_TRACKING_URI", ""))
    mlflow_ui_url: str = field(default_factory=lambda: os.environ.get("MLFLOW_UI_URL", "http://localhost:5001"))
    prometheus_ui_url: str = field(default_factory=lambda: os.environ.get("PROMETHEUS_UI_URL", "http://localhost:9090"))
    model_name: str = field(default_factory=lambda: os.environ.get("MODEL_NAME", "wearabout-encoder"))

    # Training defaults (the worker and bootstrap use these)
    backbone: str = field(default_factory=lambda: os.environ.get("BACKBONE", "resnet18"))
    img_size: int = field(default_factory=lambda: _int("IMG_SIZE", 128))
    epochs: int = field(default_factory=lambda: _int("EPOCHS", 6))
    finetune_epochs: int = field(default_factory=lambda: _int("FINETUNE_EPOCHS", 2))
    batch_size: int = field(default_factory=lambda: _int("BATCH_SIZE", 64))
    device: str = field(default_factory=lambda: os.environ.get("TRAIN_DEVICE", "auto"))

    # Retraining triggers
    feedback_trigger: int = field(default_factory=lambda: _int("FEEDBACK_TRIGGER", 50))
    drift_window: int = field(default_factory=lambda: _int("DRIFT_WINDOW", 100))
    drift_psi: float = field(default_factory=lambda: _float("DRIFT_PSI_THRESHOLD", 0.25))
    schedule_hours: float = field(default_factory=lambda: _float("RETRAIN_SCHEDULE_HOURS", 168))
    cooldown_minutes: float = field(default_factory=lambda: _float("TRIGGER_COOLDOWN_MINUTES", 30))
    worker_poll_seconds: float = field(default_factory=lambda: _float("WORKER_POLL_SECONDS", 15))

    # Promotion gate
    auto_promote: bool = field(default_factory=lambda: _bool("AUTO_PROMOTE", True))
    gate_tolerance: float = field(default_factory=lambda: _float("GATE_TOLERANCE", 0.005))
    gate_min_gain: float = field(default_factory=lambda: _float("GATE_MIN_GAIN", 0.002))
    gate_category_drop: float = field(default_factory=lambda: _float("GATE_MAX_CATEGORY_DROP", 0.03))

    keep_versions: int = field(default_factory=lambda: _int("KEEP_MODEL_VERSIONS", 3))
    reload_seconds: float = field(default_factory=lambda: _float("MODEL_RELOAD_SECONDS", 10))
    admin_token: str = field(default_factory=lambda: os.environ.get("ADMIN_TOKEN", "dev-admin-token"))
    query_crop_hours: float = field(default_factory=lambda: _float("QUERY_CROP_HOURS", 24))
    store_queries: bool = field(default_factory=lambda: _bool("STORE_QUERY_CROPS", True))
    max_upload_mb: float = field(default_factory=lambda: _float("MAX_UPLOAD_MB", 10))
    cors_origins: list[str] = field(
        default_factory=lambda: [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o]
    )

    # ---- derived locations -------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def public_dir(self) -> Path:
        return self.data_dir / "catalog" / "public"

    @property
    def local_dir(self) -> Path:
        return self.data_dir / "catalog" / "local"

    @property
    def mlops_dir(self) -> Path:
        return self.data_dir / "mlops"

    @property
    def db_path(self) -> Path:
        return self.mlops_dir / "wearabout.db"

    @property
    def queries_dir(self) -> Path:
        return self.mlops_dir / "queries"

    @property
    def model_cache(self) -> Path:
        return self.mlops_dir / "model_cache"

    @property
    def tracking_uri(self) -> str:
        if self.mlflow_uri:
            return self.mlflow_uri
        return f"sqlite:///{self.mlops_dir / 'mlflow.db'}"

    def ensure_dirs(self) -> None:
        for d in (self.mlops_dir, self.queries_dir, self.model_cache):
            d.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Re-read the environment (used by tests)."""
    global _settings
    _settings = None
