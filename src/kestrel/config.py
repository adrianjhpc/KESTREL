"""MRI sequence/scanner profile loader and Slurm shell export renderer."""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES_DIR = REPO_ROOT / "profiles"


@dataclass
class MRIProfile:
    name: str
    description: str
    modality: str = "cartesian_3d"           # cartesian_3d, flow_4d, radial_dynamic, ...
    trajectory: str = "cartesian"            # cartesian | radial | spiral | non_cartesian
    ingest: dict[str, Any] = field(default_factory=dict)
    stage0: dict[str, Any] = field(default_factory=dict)
    stage1: dict[str, Any] = field(default_factory=dict)
    storage: dict[str, Any] = field(default_factory=dict)
    stage2: dict[str, Any] = field(default_factory=dict)
    hpc: dict[str, Any] = field(default_factory=dict)


_POSIX_DEFAULT_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-(.*?)\}")


def _expand_env(obj: Any) -> Any:
    if isinstance(obj, str):
        obj = _POSIX_DEFAULT_RE.sub(lambda m: os.environ.get(m.group(1)) or m.group(2), obj)
        return os.path.expandvars(obj)
    if isinstance(obj, list):
        return [_expand_env(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    return obj


def load_profile(name_or_path: str | Path, profiles_dir: Path | None = None) -> MRIProfile:
    p = Path(name_or_path)
    if not p.exists():
        pdir = profiles_dir or DEFAULT_PROFILES_DIR
        p = pdir / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"MRI profile not found: {name_or_path} (searched {p})")

    raw = _expand_env(yaml.safe_load(p.read_text()) or {})
    return MRIProfile(
        name=str(raw.get("name", p.stem)),
        description=str(raw.get("description", "")),
        modality=str(raw.get("modality", p.stem)),
        trajectory=str(raw.get("trajectory", "cartesian")),
        ingest=dict(raw.get("ingest", {})),
        stage0=dict(raw.get("stage0", {})),
        stage1=dict(raw.get("stage1", {})),
        storage=dict(raw.get("storage", {})),
        stage2=dict(raw.get("stage2", {})),
        hpc=dict(raw.get("hpc", {})),
    )


def list_profiles(profiles_dir: Path | None = None) -> list[str]:
    pdir = profiles_dir or DEFAULT_PROFILES_DIR
    if not pdir.exists():
        return []
    return sorted(p.stem for p in pdir.glob("*.yaml"))


def profile_shell_exports(prof: MRIProfile) -> str:
    """Render shell-safe PROF_* assignments for Slurm Stage 0 / Stage 1+2."""
    s0, s1, st, s2, hpc = prof.stage0, prof.stage1, prof.storage, prof.stage2, prof.hpc
    scalars = {
        "PROF_NAME": prof.name,
        "PROF_MODALITY": prof.modality,
        "PROF_TRAJECTORY": prof.trajectory,
        "PROF_INGEST_ADAPTER": str(prof.ingest.get("adapter", "local")),
        "PROF_S0_ENABLED": "1" if s0.get("enabled", True) else "0",
        "PROF_S0_CSM_METHOD": str(s0.get("csm_method", "espirit")),
        "PROF_S0_COIL_COMPRESS": str(int(s0.get("coil_compress_channels", 0))),
        "PROF_S1_SOLVER": str(s1.get("solver", "rss_ifft")),
        "PROF_S1_BATCH_SIZE": str(int(s1.get("batch_size", 4))),
        "PROF_STORAGE_BACKEND": str(st.get("default_backend", "raw-daos")),
        "PROF_STORAGE_DTYPE": str(st.get("dtype", "complex64")),
        "PROF_STORAGE_COMPRESS": "1" if st.get("compression") else "0",
        "PROF_S2_EXPORT_FORMAT": str(s2.get("export_format", "nifti")),
        "PROF_HPC_S0_NODES": str(int(hpc.get("stage0_nodes", 1))),
        "PROF_HPC_S12_NODES": str(int(hpc.get("stage12_nodes", 1))),
        "PROF_HPC_S1_RPN": str(int(hpc.get("s1_ranks_per_node", 2))),
        "PROF_HPC_S1_WORKERS": str(int(hpc.get("s1_workers", 8))),
        "PROF_HPC_S2_RPN": str(int(hpc.get("s2_ranks_per_node", 4))),
    }
    return "\n".join(f"{k}={shlex.quote(v)}" for k, v in scalars.items())

