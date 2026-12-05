"""Explicit checkpoint metadata for Bomberman PPO checkpoints.

Pure-RL checkpoints carry a `bomberman_meta.json` entry embedded inside the SB3 `.zip`
archive (ignored by `PPO.load`), mirrored as `run_manifest.json` in the run directory.
Legacy checkpoints (v3-v14) carry neither and resolve to `pure_rl=False`.
"""

import json
import os
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

META_ENTRY_NAME = "bomberman_meta.json"
RUN_MANIFEST_NAME = "run_manifest.json"
META_SCHEMA_VERSION = 1

PURE_OBS_VERSION = "raw_16ch_v1"
PURE_EGO_OBS_VERSION = "ego_13x13_v1"
PURE_EGO_V2_OBS_VERSION = "ego_13x13_v2"
PURE_ACTION_MAPPING_VERSION = "discrete6_v1"
PURE_ENV_VERSION = "bomberman_env_v2_pure"
# Index -> engine command; shared by training, evaluation, and GUI inference.
ACTION_MAPPING_DISCRETE6: List[str] = ["NONE", "UP", "DOWN", "LEFT", "RIGHT", "PLACE_BOMB"]


@dataclass
class CheckpointMetadata:
    schema_version: int = META_SCHEMA_VERSION
    pure_rl: bool = False
    algorithm: str = "unknown"
    policy_class: str = "unknown"
    features_extractor: str = "BombermanCNN"
    obs_version: str = "legacy"
    obs_shape: List[int] = field(default_factory=lambda: [17, 13, 15])
    action_mapping_version: str = PURE_ACTION_MAPPING_VERSION
    action_mapping: List[str] = field(default_factory=lambda: list(ACTION_MAPPING_DISCRETE6))
    env_version: str = "legacy"
    tactical_shield: bool = True
    action_masking: bool = True
    pbrs: bool = True
    curriculum_stage: Optional[int] = None
    reward_weights: Dict[str, float] = field(default_factory=dict)
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    run_name: Optional[str] = None
    source: str = "legacy_inferred"

    @property
    def n_channels(self) -> int:
        return int(self.obs_shape[0]) if self.obs_shape else 17

    @property
    def is_ego_obs(self) -> bool:
        return (
            self.obs_version in (PURE_EGO_OBS_VERSION, PURE_EGO_V2_OBS_VERSION)
            or (len(self.obs_shape) == 3 and int(self.obs_shape[1]) == 13 and int(self.obs_shape[2]) == 13)
        )

    @property
    def is_ego_v2(self) -> bool:
        return self.obs_version == PURE_EGO_V2_OBS_VERSION or (
            self.pure_rl and self.n_channels == 26 and self.is_ego_obs
        )

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("source", None)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any], source: str) -> "CheckpointMetadata":
        known = {f for f in cls.__dataclass_fields__ if f != "source"}
        kwargs = {k: v for k, v in data.items() if k in known}
        meta = cls(**kwargs)
        meta.source = source
        return meta


def make_pure_rl_metadata(
    curriculum_stage: Optional[int],
    reward_weights: Dict[str, float],
    hyperparameters: Dict[str, Any],
    obs_shape: List[int],
    run_name: Optional[str] = None,
    obs_version: str = PURE_EGO_OBS_VERSION,
    features_extractor: str = "EgoCNN",
) -> CheckpointMetadata:
    return CheckpointMetadata(
        pure_rl=True,
        algorithm="PPO",
        policy_class="ActorCriticCnnPolicy",
        features_extractor=features_extractor,
        obs_version=obs_version,
        obs_shape=[int(x) for x in obs_shape],
        action_mapping_version=PURE_ACTION_MAPPING_VERSION,
        env_version=PURE_ENV_VERSION,
        tactical_shield=False,
        action_masking=False,
        pbrs=False,
        curriculum_stage=curriculum_stage,
        reward_weights=dict(reward_weights),
        hyperparameters=dict(hyperparameters),
        run_name=run_name,
        source="explicit",
    )


def _zip_path(model_path: Union[str, Path]) -> Optional[str]:
    path_str = str(model_path)
    if os.path.isfile(path_str):
        return path_str
    if os.path.isfile(path_str + ".zip"):
        return path_str + ".zip"
    return None


def embed_metadata_in_zip(zip_path: Union[str, Path], metadata: CheckpointMetadata) -> None:
    """Writes (or replaces) `bomberman_meta.json` inside an SB3 checkpoint archive."""
    resolved = _zip_path(zip_path)
    if resolved is None:
        raise FileNotFoundError(f"Checkpoint archive not found: {zip_path}")
    payload = json.dumps(metadata.to_dict(), indent=2, sort_keys=True)
    with zipfile.ZipFile(resolved, "r") as zf:
        has_entry = META_ENTRY_NAME in zf.namelist()
    if not has_entry:
        with zipfile.ZipFile(resolved, "a", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(META_ENTRY_NAME, payload)
        return
    # Rewrite the archive without the stale entry (zipfile cannot replace in place).
    tmp_path = resolved + ".meta_tmp"
    with zipfile.ZipFile(resolved, "r") as src, zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.filename != META_ENTRY_NAME:
                dst.writestr(item, src.read(item.filename))
        dst.writestr(META_ENTRY_NAME, payload)
    os.replace(tmp_path, resolved)


def save_ppo_with_metadata(model: Any, path: Union[str, Path], metadata: CheckpointMetadata) -> str:
    """Saves an SB3 model and embeds the metadata entry. Returns the resolved `.zip` path."""
    path_str = str(path)
    model.save(path_str)
    zip_file = path_str if path_str.endswith(".zip") else path_str + ".zip"
    embed_metadata_in_zip(zip_file, metadata)
    return zip_file


def write_run_manifest(dir_path: Union[str, Path], metadata: CheckpointMetadata) -> str:
    os.makedirs(str(dir_path), exist_ok=True)
    out = os.path.join(str(dir_path), RUN_MANIFEST_NAME)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metadata.to_dict(), f, indent=2, sort_keys=True)
    return out


def read_embedded_metadata(model_path: Union[str, Path]) -> Optional[CheckpointMetadata]:
    resolved = _zip_path(model_path)
    if resolved is None or not zipfile.is_zipfile(resolved):
        return None
    try:
        with zipfile.ZipFile(resolved, "r") as zf:
            if META_ENTRY_NAME not in zf.namelist():
                return None
            data = json.loads(zf.read(META_ENTRY_NAME).decode("utf-8"))
        return CheckpointMetadata.from_dict(data, source="embedded")
    except (OSError, ValueError, zipfile.BadZipFile):
        return None


def read_run_manifest(model_path: Union[str, Path]) -> Optional[CheckpointMetadata]:
    """Looks for `run_manifest.json` next to the checkpoint and in up to two parent directories."""
    resolved = _zip_path(model_path) or str(model_path)
    directory = Path(resolved).resolve().parent
    for candidate_dir in (directory, directory.parent, directory.parent.parent):
        manifest = candidate_dir / RUN_MANIFEST_NAME
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                return CheckpointMetadata.from_dict(data, source="run_manifest")
            except (OSError, ValueError):
                return None
    return None


def legacy_metadata_from_model(model: Any = None) -> CheckpointMetadata:
    """Builds metadata for checkpoints that predate explicit metadata (v3-v14)."""
    algorithm = type(model).__name__ if model is not None else "unknown"
    obs_shape = [17, 13, 15]
    if model is not None:
        shape = getattr(getattr(model, "observation_space", None), "shape", None)
        if shape and len(shape) == 3:
            obs_shape = [int(x) for x in shape]
    return CheckpointMetadata(
        pure_rl=False,
        algorithm=algorithm,
        policy_class=type(getattr(model, "policy", None)).__name__ if model is not None else "unknown",
        obs_version=f"legacy_{obs_shape[0]}ch",
        obs_shape=obs_shape,
        env_version="legacy",
        tactical_shield=True,
        action_masking=(algorithm == "MaskablePPO"),
        pbrs=True,
        source="legacy_inferred",
    )


def read_checkpoint_metadata(model_path: Union[str, Path], model: Any = None) -> CheckpointMetadata:
    """Resolution order: embedded zip entry -> run manifest -> legacy inference."""
    meta = read_embedded_metadata(model_path)
    if meta is not None:
        return meta
    meta = read_run_manifest(model_path)
    if meta is not None:
        return meta
    return legacy_metadata_from_model(model)
