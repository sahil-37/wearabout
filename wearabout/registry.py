"""Model registry on MLflow.

A *bundle* is a folder with everything serving needs for one model version:

    encoder.onnx           the encoder, exported for onnxruntime
    encoder.pt             PyTorch weights + proxies (warm start for the next run)
    config.json            backbone, image size, label classes, catalog hashes
    embeddings_<src>.npy   catalog embeddings for each catalog source
    ids_<src>.json         item ids, row-aligned with the embeddings
    eval.json              offline metrics on the public test split

Each training run logs its bundle as MLflow run artifacts and registers a
model version. Aliases mark the roles:

    champion    the version the API serves
    challenger  the latest candidate (promoted or not)
    previous    the champion before the last promotion (rollback target)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous"


class Registry:
    def __init__(self, tracking_uri: str, model_name: str, cache_dir: Path):
        self.uri = tracking_uri
        self.name = model_name
        self.cache = Path(cache_dir)
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    # ---- writing ----------------------------------------------------------
    def ensure_model(self) -> None:
        try:
            self.client.get_registered_model(self.name)
        except MlflowException:
            self.client.create_registered_model(
                self.name, description="Wearabout image encoder + catalog embeddings bundle")

    def register(self, run_id: str, tags: dict | None = None) -> str:
        """Register the ``bundle`` artifact of ``run_id`` as a new model version."""
        self.ensure_model()
        source = f"{self.client.get_run(run_id).info.artifact_uri}/bundle"
        mv = self.client.create_model_version(self.name, source=source, run_id=run_id,
                                              tags={k: str(v) for k, v in (tags or {}).items()})
        return str(mv.version)

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.name, alias, str(version))

    def set_tag(self, version: str, key: str, value) -> None:
        self.client.set_model_version_tag(self.name, str(version), key, str(value))

    def promote(self, version: str) -> str | None:
        """Make ``version`` champion; the old champion becomes ``previous``."""
        old = self.alias_version(CHAMPION)
        if old == str(version):
            return old
        if old:
            self.set_alias(PREVIOUS, old)
        self.set_alias(CHAMPION, version)
        return old

    def rollback(self) -> tuple[str, str]:
        """Swap champion and previous. Returns (new champion, demoted version)."""
        prev, cur = self.alias_version(PREVIOUS), self.alias_version(CHAMPION)
        if not prev:
            raise ValueError("no previous champion to roll back to")
        self.set_alias(CHAMPION, prev)
        if cur:
            self.set_alias(PREVIOUS, cur)
        return prev, cur

    # ---- reading ----------------------------------------------------------
    def alias_version(self, alias: str) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(self.name, alias).version)
        except MlflowException:
            return None

    def versions(self) -> list[dict]:
        try:
            mvs = self.client.search_model_versions(f"name='{self.name}'")
        except MlflowException:
            return []
        aliases: dict[str, list[str]] = {}
        try:
            for a, v in self.client.get_registered_model(self.name).aliases.items():
                aliases.setdefault(str(v), []).append(a)
        except MlflowException:
            pass
        out = []
        for mv in sorted(mvs, key=lambda m: int(m.version), reverse=True):
            run = self.client.get_run(mv.run_id) if mv.run_id else None
            out.append({
                "version": str(mv.version),
                "aliases": sorted(aliases.get(str(mv.version), [])),
                "created": mv.creation_timestamp / 1000,
                "run_id": mv.run_id,
                "tags": dict(mv.tags),
                "metrics": dict(run.data.metrics) if run else {},
                "params": dict(run.data.params) if run else {},
            })
        return out

    def run_id(self, version: str) -> str:
        return self.client.get_model_version(self.name, str(version)).run_id

    def _source(self, version: str) -> str:
        return self.client.get_model_version(self.name, str(version)).source

    def download(self, version: str) -> Path:
        """Local path of a bundle.

        With a local artifact store (the default) the bundle is used in place,
        so nothing is copied. With a remote MLflow server it is downloaded into
        the cache once per version.
        """
        src = self._source(version)
        if src.startswith("file://") or src.startswith("/"):
            local = Path(urlparse(src).path) if src.startswith("file://") else Path(src)
            if not (local / "config.json").exists():
                raise FileNotFoundError(f"artifacts of v{version} were pruned by the retention policy")
            return local
        dest = self.cache / f"v{version}"
        if (dest / "config.json").exists():
            return dest
        tmp = self.cache / f".v{version}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        mlflow.artifacts.download_artifacts(run_id=self.run_id(version), artifact_path="bundle",
                                            dst_path=str(tmp), tracking_uri=self.uri)
        shutil.rmtree(dest, ignore_errors=True)
        (tmp / "bundle").rename(dest)
        shutil.rmtree(tmp, ignore_errors=True)
        return dest

    # ---- retention ----------------------------------------------------------
    def apply_retention(self, keep_last: int) -> list[str]:
        """Delete bundle files of old versions to bound disk use.

        Kept: every aliased version (champion, challenger, previous) and the
        ``keep_last`` newest. Pruned versions keep their MLflow run, metrics
        and registry entry, tagged ``artifacts=pruned``; only the files go.
        """
        from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository

        versions = self.versions()
        keep = {v["version"] for v in versions if v["aliases"]}
        keep |= {v["version"] for v in versions[:keep_last]}
        pruned = []
        for v in versions:
            if v["version"] in keep or v["tags"].get("artifacts") == "pruned":
                continue
            try:
                get_artifact_repository(self._source(v["version"])).delete_artifacts()
            except Exception:  # already gone or store without delete support
                pass
            shutil.rmtree(self.cache / f"v{v['version']}", ignore_errors=True)
            self.set_tag(v["version"], "artifacts", "pruned")
            pruned.append(v["version"])
        for d in self.cache.glob("v*"):  # stale download cache (remote mode)
            if d.name[1:] not in keep:
                shutil.rmtree(d, ignore_errors=True)
        return pruned

    def bundle_eval(self, version: str) -> dict:
        return json.loads((self.download(version) / "eval.json").read_text())
