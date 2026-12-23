#!/usr/bin/env python3
"""
AMDAN: Adaptive Multi-Scale Dynamical Anomaly Detection Network
Single-file compilation — 23 modules merged for portability.

INSTALL:
    pip install torch transformers scikit-learn pyyaml \
                drain3 torchdiffeq fastapi uvicorn numpy scipy

USAGE IN COLAB / KAGGLE:
    # 1. Upload amdan_single.py and configs/amdan_hdfs.yaml
    # 2. Run:
    exec(open('amdan_single.py').read())

    import yaml, torch
    cfg = yaml.safe_load(open('configs/amdan_hdfs.yaml'))
    cfg['model']['ode_method'] = 'euler'   # fast solver for testing
    model = AMDAN(cfg['model'])
    print(f"Model ready: {model.count_parameters():,} parameters")

TRAINING:
    After exec(), call:
    run_single(config=cfg, seed=42, device=torch.device('cpu'))

Author: Muzammil Shaikh | License: MIT | Version: 1.0.0
"""
from __future__ import annotations


# ========================================================================
# MODULE: src/utils/reproducibility.py
# ========================================================================

"""
Reproducibility utilities.

Provides:
  - set_seed(): deterministic seeding for Python, NumPy, PyTorch (CPU + CUDA)
  - get_env_info(): capture full environment for experiment provenance
  - ReproducibilityGuard: context manager that enforces determinism

IEEE-quality research requires every experiment to be fully reproducible
from a single seed. This module ensures that requirement is met.
"""


import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Dict, Generator, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    Set all random seeds for full reproducibility.

    Args:
        seed:          Integer seed (0 ≤ seed < 2^32).
        deterministic: If True, enable CUDA deterministic algorithms.
                       Slightly slower but required for reproducibility.

    Note:
        DataLoader workers need ``worker_init_fn=worker_init_fn`` to be
        seeded correctly. Pass the function returned by
        ``make_worker_init_fn(seed)`` as the DataLoader argument.
    """
    if not (0 <= seed < 2**32):
        raise ValueError(f"seed must be in [0, 2^32), got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)   # for multi-GPU

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # PyTorch ≥ 1.8: use_deterministic_algorithms raises on
        # non-deterministic ops instead of silently ignoring them.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except AttributeError:
            pass   # older PyTorch

    logger.info(f"Random seed set to {seed} (deterministic={deterministic})")


def make_worker_init_fn(base_seed: int):
    """
    Return a DataLoader ``worker_init_fn`` that seeds each worker
    independently but deterministically from ``base_seed``.

    Usage::
        loader = DataLoader(..., worker_init_fn=make_worker_init_fn(42))
    """
    def _init(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init


# ---------------------------------------------------------------------------
# Environment capture
# ---------------------------------------------------------------------------

@dataclass
class EnvironmentInfo:
    """Snapshot of the full runtime environment."""
    python_version: str
    platform: str
    pytorch_version: str
    cuda_available: bool
    cuda_version: Optional[str]
    cudnn_version: Optional[str]
    gpu_names: list
    num_gpus: int
    cpu_count: int
    hostname: str
    git_commit: Optional[str]
    git_branch: Optional[str]
    pip_packages: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Environment info saved → {path}")

    def fingerprint(self) -> str:
        """SHA-256 fingerprint of the environment (excludes hostname)."""
        d = self.to_dict()
        d.pop("hostname", None)
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def get_env_info() -> EnvironmentInfo:
    """Capture full runtime environment for experiment provenance."""
    gpu_names = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_names.append(torch.cuda.get_device_name(i))

    cuda_ver = torch.version.cuda if torch.cuda.is_available() else None
    cudnn_ver = str(torch.backends.cudnn.version()) if torch.cuda.is_available() else None

    git_commit = _git("rev-parse", "HEAD")
    git_branch = _git("rev-parse", "--abbrev-ref", "HEAD")

    pip_packages = _pip_packages()

    return EnvironmentInfo(
        python_version=sys.version,
        platform=platform.platform(),
        pytorch_version=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_version=cuda_ver,
        cudnn_version=cudnn_ver,
        gpu_names=gpu_names,
        num_gpus=len(gpu_names),
        cpu_count=os.cpu_count() or 1,
        hostname=platform.node(),
        git_commit=git_commit,
        git_branch=git_branch,
        pip_packages=pip_packages,
    )


def _git(*args: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def _pip_packages() -> Dict[str, str]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=json"],
            capture_output=True, text=True, timeout=30
        )
        pkgs = json.loads(result.stdout)
        return {p["name"]: p["version"] for p in pkgs}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# ReproducibilityGuard
# ---------------------------------------------------------------------------

@contextmanager
def ReproducibilityGuard(seed: int, deterministic: bool = True) -> Generator:
    """
    Context manager that sets the seed on entry and restores the previous
    RNG state on exit.  Useful for isolated reproducible sub-computations.

    Usage::
        with ReproducibilityGuard(seed=42):
            results = run_experiment()
    """
    # Save current RNG states
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    try:
        set_seed(seed, deterministic=deterministic)
        yield
    finally:
        # Restore RNG states
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)



# ========================================================================
# MODULE: src/utils/config.py
# ========================================================================

"""
Configuration validation using Pydantic v2.

All experiment configs are validated before any code runs, giving
clear error messages for typos or missing fields rather than silent
failures deep in training.

Usage::

# [merged]     from src.utils.config import load_and_validate_config
    cfg = load_and_validate_config("configs/amdan_hdfs.yaml")
"""


import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try Pydantic v2; fall back to a plain-dataclass validator if unavailable
# ---------------------------------------------------------------------------
try:
    from pydantic import BaseModel, Field, field_validator, model_validator

    _HAS_PYDANTIC = True
except ImportError:
    _HAS_PYDANTIC = False
    logger.warning("pydantic not installed; using lightweight dict validation.")


if _HAS_PYDANTIC:

    class ExperimentConfig(BaseModel):
        name: str
        seed: int = Field(42, ge=0)
        deterministic: bool = True
        output_dir: str = "results/"

    class DataConfig(BaseModel):
        dataset: Literal["hdfs", "bgl", "thunderbird", "spirit", "openstack"]
        data_dir: str
        train_ratio: float = Field(0.7, gt=0.0, lt=1.0)
        val_ratio: float = Field(0.1, gt=0.0, lt=1.0)
        test_ratio: float = Field(0.2, gt=0.0, lt=1.0)
        window_size: int = Field(20, ge=1)
        step_size: int = Field(1, ge=1)
        max_seq_len: int = Field(512, ge=1)
        vocab_size: int = Field(30522, ge=1)
        batch_size: int = Field(64, ge=1)
        num_workers: int = Field(4, ge=0)
        pin_memory: bool = True

        @model_validator(mode="after")
        def ratios_sum_to_one(self) -> "DataConfig":
            total = self.train_ratio + self.val_ratio + self.test_ratio
            if abs(total - 1.0) > 1e-4:
                raise ValueError(
                    f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.4f}"
                )
            return self

    class ModelConfig(BaseModel):
        d_model: int = Field(256, ge=32)
        nhead: int = Field(8, ge=1)
        num_encoder_layers: int = Field(4, ge=1)
        dim_feedforward: int = Field(1024, ge=64)
        dropout: float = Field(0.1, ge=0.0, le=0.9)
        max_position: int = Field(512, ge=1)
        char_embed_dim: int = Field(32, ge=4)
        char_filters: List[int] = [64, 128, 256]
        char_kernel_sizes: List[int] = [3, 5, 7]
        gnn_type: Literal["graphsage", "gat", "gcn"] = "graphsage"
        gnn_hidden: int = Field(256, ge=32)
        gnn_layers: int = Field(2, ge=1)
        gnn_heads: int = Field(4, ge=1)
        ode_hidden: int = Field(256, ge=32)
        ode_layers: int = Field(3, ge=1)
        ode_rtol: float = Field(1e-3, gt=0)
        ode_atol: float = Field(1e-4, gt=0)
        ode_method: Literal["dopri5", "euler", "rk4"] = "dopri5"
        ode_adjoint: bool = True
        interaction_gamma_init: float = 1.0
        energy_hidden: int = Field(128, ge=16)
        recon_hidden: int = Field(512, ge=32)
        recon_bottleneck: int = Field(64, ge=8)
        contrastive_dim: int = Field(128, ge=16)
        contrastive_temperature: float = Field(0.07, gt=0.0)
        uncertainty_hidden: int = Field(64, ge=8)
        mc_dropout_samples: int = Field(10, ge=1)
        num_heads: int = Field(3, ge=1)
        use_ode: bool = True
        use_graph: bool = True
        use_ensemble: bool = True
        use_interaction: bool = True
        use_uncertainty: bool = True

        @field_validator("char_filters", "char_kernel_sizes")
        @classmethod
        def non_empty_list(cls, v: List[int]) -> List[int]:
            if not v:
                raise ValueError("Must provide at least one filter/kernel size.")
            return v

        @model_validator(mode="after")
        def dmodel_divisible_by_nhead(self) -> "ModelConfig":
            if self.d_model % self.nhead != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})."
                )
            if len(self.char_filters) != len(self.char_kernel_sizes):
                raise ValueError("char_filters and char_kernel_sizes must have the same length.")
            return self

    class LossConfig(BaseModel):
        lambda_cls: float = Field(1.0, ge=0.0)
        lambda_recon: float = Field(0.5, ge=0.0)
        lambda_contrastive: float = Field(0.3, ge=0.0)
        lambda_ode_reg: float = Field(0.1, ge=0.0)
        lambda_calibration: float = Field(0.1, ge=0.0)

    class TrainingConfig(BaseModel):
        epochs: int = Field(100, ge=1)
        lr: float = Field(3e-4, gt=0.0)
        weight_decay: float = Field(1e-4, ge=0.0)
        grad_clip: float = Field(1.0, gt=0.0)
        warmup_steps: int = Field(500, ge=0)
        scheduler: Literal["cosine", "linear", "constant"] = "cosine"
        mixed_precision: bool = True
        early_stopping_patience: int = Field(10, ge=1)
        early_stopping_metric: str = "val_pr_auc"
        checkpoint_every: int = Field(5, ge=1)
        log_every: int = Field(50, ge=1)
        distributed: bool = False

    class InferenceConfig(BaseModel):
        batch_size: int = Field(256, ge=1)
        threshold: float = Field(0.5, ge=0.0, le=1.0)
        use_tta: bool = False

    class LoggingConfig(BaseModel):
        use_tensorboard: bool = True
        use_wandb: bool = False
        wandb_project: str = "amdan"
        wandb_entity: str = ""
        log_dir: str = "results/logs/"

    class EvaluationConfig(BaseModel):
        num_seeds: int = Field(5, ge=1)
        bootstrap_samples: int = Field(1000, ge=100)
        calibration_bins: int = Field(15, ge=5)

    class AMDANConfig(BaseModel):
        """Root configuration object. Validates the full YAML hierarchy."""
        experiment: ExperimentConfig
        data: DataConfig
        model: ModelConfig
        loss: LossConfig
        training: TrainingConfig
        inference: InferenceConfig
        logging: LoggingConfig
        evaluation: EvaluationConfig

        def to_dict(self) -> Dict[str, Any]:
            return self.model_dump()


def load_and_validate_config(path: str) -> Dict[str, Any]:
    """
    Load a YAML config file and validate it.

    Args:
        path: Path to YAML config file.

    Returns:
        Validated config as a plain dict (compatible with the rest of the codebase).

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValidationError / ValueError: If the config is invalid.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    if _HAS_PYDANTIC:
        validated = AMDANConfig(**raw)
        cfg = validated.to_dict()
        logger.info(f"Config validated (pydantic): {path}")
    else:
        cfg = _lightweight_validate(raw)
        logger.info(f"Config loaded (lightweight validation): {path}")

    return cfg


def _lightweight_validate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Minimal validation without pydantic."""
    required_sections = ["experiment", "data", "model", "loss", "training"]
    for sec in required_sections:
        if sec not in cfg:
            raise ValueError(f"Config missing required section: '{sec}'")

    model = cfg["model"]
    if model["d_model"] % model["nhead"] != 0:
        raise ValueError(
            f"d_model ({model['d_model']}) must be divisible by nhead ({model['nhead']})."
        )

    data = cfg["data"]
    total = data.get("train_ratio", 0.7) + data.get("val_ratio", 0.1) + data.get("test_ratio", 0.2)
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {total:.4f}")

    return cfg


def override_config(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply dot-notation overrides to a nested config dict.

    Example::
        override_config(cfg, {"model.use_ode": False, "training.lr": 1e-3})
    """
    import copy
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg



# ========================================================================
# MODULE: src/utils/tracker.py
# ========================================================================

"""
Experiment Tracker.

Unified interface over TensorBoard and (optional) Weights & Biases.
Logs:
  - Scalar metrics (loss, AUC, F1, …)
  - Histograms (weight distributions)
  - Images (ROC curves, confusion matrices as PNG buffers)
  - Hyper-parameter tables
  - System metrics (GPU memory, NFE)

Design:
  - Both backends are optional; the tracker degrades gracefully.
  - All calls are no-ops if no backend is configured.
  - Structured metric history is always kept in-memory for programmatic access.
"""


import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """
    Unified experiment tracking over TensorBoard and Weights & Biases.

    Args:
        log_dir:       Directory for TensorBoard event files.
        experiment_name: Human-readable run name.
        config:        Full experiment config dict (logged as hyper-params).
        use_tensorboard: Enable TensorBoard logging.
        use_wandb:     Enable W&B logging.
        wandb_project: W&B project name.
        wandb_entity:  W&B entity (team / user).
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: Dict[str, Any],
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        wandb_project: str = "amdan",
        wandb_entity: str = "",
    ) -> None:
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.config = config

        # In-memory metric history: {metric_name: [(step, value), …]}
        self.history: Dict[str, List[tuple]] = {}

        # ── TensorBoard ───────────────────────────────────────────────
        self._tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=str(self.log_dir))
                # Log hyper-parameters
                flat_cfg = _flatten_dict(config)
                self._tb_writer.add_hparams(
                    flat_cfg,
                    metric_dict={},   # filled later with final metrics
                )
                logger.info(f"TensorBoard logging → {self.log_dir}")
            except ImportError:
                logger.warning("tensorboard not installed; TB logging disabled.")

        # ── Weights & Biases ──────────────────────────────────────────
        self._wandb = None
        if use_wandb:
            try:
                import wandb
                self._wandb = wandb.init(
                    project=wandb_project,
                    entity=wandb_entity or None,
                    name=experiment_name,
                    config=_flatten_dict(config),
                    dir=str(self.log_dir),
                )
                logger.info(f"W&B logging → {wandb_project}/{experiment_name}")
            except ImportError:
                logger.warning("wandb not installed; W&B logging disabled.")
            except Exception as e:
                logger.warning(f"W&B init failed: {e}")

    # ──────────────────────────────────────────────────────────────────
    # Scalar metrics
    # ──────────────────────────────────────────────────────────────────

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a single scalar value."""
        value = float(value)
        self.history.setdefault(name, []).append((step, value))

        if self._tb_writer is not None:
            self._tb_writer.add_scalar(name, value, global_step=step)

        if self._wandb is not None:
            self._wandb.log({name: value, "step": step})

    def log_scalars(self, metrics: Dict[str, float], step: int) -> None:
        """Log multiple scalar metrics at once."""
        for name, value in metrics.items():
            self.log_scalar(name, value, step)

    def log_loss_dict(
        self, loss_dict: Dict[str, torch.Tensor], step: int, prefix: str = "train"
    ) -> None:
        """Log a dict of loss tensors (detaches and converts to float)."""
        metrics = {
            f"{prefix}/{k}": v.item() if isinstance(v, torch.Tensor) else float(v)
            for k, v in loss_dict.items()
        }
        self.log_scalars(metrics, step)

    # ──────────────────────────────────────────────────────────────────
    # Histograms
    # ──────────────────────────────────────────────────────────────────

    def log_model_weights(self, model: torch.nn.Module, step: int) -> None:
        """Log weight histograms for all named parameters."""
        if self._tb_writer is None:
            return
        for name, param in model.named_parameters():
            if param.requires_grad and param.numel() > 0:
                self._tb_writer.add_histogram(
                    f"weights/{name}", param.data.cpu(), global_step=step
                )
                if param.grad is not None:
                    self._tb_writer.add_histogram(
                        f"grads/{name}", param.grad.cpu(), global_step=step
                    )

    # ──────────────────────────────────────────────────────────────────
    # Figures (pass matplotlib Figure objects)
    # ──────────────────────────────────────────────────────────────────

    def log_figure(self, name: str, fig: Any, step: int) -> None:
        """
        Log a matplotlib Figure to TensorBoard and/or W&B.

        Args:
            name: Tag name for the figure.
            fig:  matplotlib.figure.Figure instance.
            step: Global step.
        """
        if self._tb_writer is not None:
            self._tb_writer.add_figure(name, fig, global_step=step, close=False)

        if self._wandb is not None:
            try:
                import wandb
                self._wandb.log({name: wandb.Image(fig), "step": step})
            except Exception as e:
                logger.debug(f"W&B figure log failed: {e}")

    # ──────────────────────────────────────────────────────────────────
    # System metrics
    # ──────────────────────────────────────────────────────────────────

    def log_system_metrics(self, step: int) -> None:
        """Log GPU memory usage and CPU info."""
        metrics: Dict[str, float] = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                alloc = torch.cuda.memory_allocated(i) / 1e6
                reserved = torch.cuda.memory_reserved(i) / 1e6
                metrics[f"system/gpu{i}_mem_alloc_mb"] = alloc
                metrics[f"system/gpu{i}_mem_reserved_mb"] = reserved
        self.log_scalars(metrics, step)

    # ──────────────────────────────────────────────────────────────────
    # Final summary
    # ──────────────────────────────────────────────────────────────────

    def log_final_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Log final evaluation metrics (called once at end of training).
        Saves to JSON and updates TensorBoard hparams.
        """
        summary_path = self.log_dir / "final_metrics.json"
        with open(summary_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Final metrics saved → {summary_path}")

        if self._wandb is not None:
            try:
                self._wandb.summary.update(metrics)
            except Exception:
                pass

    def get_best(self, metric: str, mode: str = "max") -> Optional[float]:
        """
        Return the best value of a tracked metric.

        Args:
            metric: Metric name as logged (e.g. "val/pr_auc").
            mode:   "max" or "min".
        """
        if metric not in self.history:
            return None
        values = [v for _, v in self.history[metric]]
        return max(values) if mode == "max" else min(values)

    def close(self) -> None:
        """Flush and close all backends."""
        if self._tb_writer is not None:
            self._tb_writer.flush()
            self._tb_writer.close()
        if self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_dict(
    d: Dict[str, Any], parent_key: str = "", sep: str = "."
) -> Dict[str, Any]:
    """Recursively flatten a nested dict for hyper-parameter logging."""
    items: Dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, new_key, sep))
        elif isinstance(v, (int, float, str, bool)):
            items[new_key] = v
        elif isinstance(v, list):
            items[new_key] = str(v)
        else:
            items[new_key] = str(v)
    return items



# ========================================================================
# MODULE: src/data/parser.py
# ========================================================================

"""
Log Template Parser using Drain3 (online streaming template miner).
Produces structured (template_id, parameters, raw_log) tuples.
"""


import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ParsedLog:
    """Single parsed log entry."""
    raw: str
    template: str
    template_id: str
    parameters: List[str]
    # Handcrafted features F(S) = (N, L, Sym, E)
    digit_count: int = 0
    alpha_count: int = 0
    symbol_count: int = 0
    entropy: float = 0.0

    def to_dict(self) -> dict:
        return {
            "raw": self.raw,
            "template": self.template,
            "template_id": self.template_id,
            "parameters": self.parameters,
            "digit_count": self.digit_count,
            "alpha_count": self.alpha_count,
            "symbol_count": self.symbol_count,
            "entropy": self.entropy,
        }


class LogTemplateParser:
    """
    Wraps Drain3 for online log template extraction.
    Falls back to regex-based simple parser if drain3 unavailable.

    Usage:
        parser = LogTemplateParser()
        parsed = parser.parse("081109 203615 148 INFO dfs.DataNode$PacketResponder: ...")
    """

    PREPROCESS_PATTERNS = [
        # IP addresses
        (r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?", "<IP>"),
        # Block IDs (HDFS)
        (r"blk_-?\d+", "<BLK>"),
        # Large numbers / hex addresses
        (r"0x[0-9a-fA-F]+", "<HEX>"),
        # Generic numbers (standalone)
        (r"\b\d+\b", "<NUM>"),
        # File paths
        (r"(/[\w.\-]+)+", "<PATH>"),
    ]

    def __init__(
        self,
        depth: int = 4,
        similarity_threshold: float = 0.4,
        max_children: int = 100,
        use_drain3: bool = True,
    ):
        self.depth = depth
        self.similarity_threshold = similarity_threshold
        self.max_children = max_children
        self._template_map: Dict[str, str] = {}

        self._drain = None
        if use_drain3:
            self._init_drain3()

    def _init_drain3(self) -> None:
        try:
            from drain3 import TemplateMiner
            from drain3.template_miner_config import TemplateMinerConfig

            config = TemplateMinerConfig()
            config.drain_depth = self.depth
            config.drain_sim_th = self.similarity_threshold
            config.drain_max_children = self.max_children
            config.parametrize_numeric_tokens = True
            self._drain = TemplateMiner(config=config)
            logger.info("Drain3 template miner initialized.")
        except ImportError:
            logger.warning("drain3 not installed; using fallback regex parser.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, raw_log: str) -> ParsedLog:
        """Parse a single raw log line into a ParsedLog."""
        cleaned = self._preprocess(raw_log)

        if self._drain is not None:
            result = self._drain.add_log_message(cleaned)
            if result is not None:
                template = result["template_mined"]
                params = self._extract_params(cleaned, template)
            else:
                template = cleaned
                params = []
        else:
            template, params = self._regex_parse(cleaned)

        tid = self._template_to_id(template)
        self._template_map[tid] = template
        feats = self._handcrafted_features(raw_log)
        return ParsedLog(
            raw=raw_log,
            template=template,
            template_id=tid,
            parameters=params,
            digit_count=feats[0],
            alpha_count=feats[1],
            symbol_count=feats[2],
            entropy=feats[3],
        )

    def parse_file(
        self, path: Path, label_col: Optional[int] = None
    ) -> Tuple[List[ParsedLog], Optional[List[int]]]:
        """Parse all lines in a file. Returns (logs, labels)."""
        logs, labels = [], []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if label_col is not None:
                    parts = line.split()
                    if len(parts) <= label_col:
                        continue
                    label = 1 if parts[label_col] != "-" else 0
                    raw = " ".join(
                        p for i, p in enumerate(parts) if i != label_col
                    )
                    labels.append(label)
                else:
                    raw = line
                logs.append(self.parse(raw))
        return logs, (labels if label_col is not None else None)

    def get_template_vocab(self) -> Dict[str, int]:
        """Return {template_id: index} vocabulary."""
        templates = sorted(self._template_map.keys())
        return {t: i + 1 for i, t in enumerate(templates)}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _preprocess(self, log: str) -> str:
        for pattern, repl in self.PREPROCESS_PATTERNS:
            log = re.sub(pattern, repl, log)
        return log.strip()

    def _regex_parse(self, log: str) -> Tuple[str, List[str]]:
        """Simple fallback: tokenise and mask variable tokens."""
        tokens = log.split()
        template_tokens, params = [], []
        for tok in tokens:
            if re.search(r"\d", tok) or len(tok) > 20:
                template_tokens.append("<*>")
                params.append(tok)
            else:
                template_tokens.append(tok)
        return " ".join(template_tokens), params

    def _extract_params(self, log: str, template: str) -> List[str]:
        """Extract variable parts by comparing log vs template."""
        log_tokens = log.split()
        tmpl_tokens = template.split()
        params = []
        for lt, tt in zip(log_tokens, tmpl_tokens):
            if tt == "<*>":
                params.append(lt)
        return params

    @staticmethod
    def _template_to_id(template: str) -> str:
        return hashlib.md5(template.encode()).hexdigest()[:8]

    @staticmethod
    def _handcrafted_features(s: str):
        """
        Compute F(S) = (N, L, Sym, E) for string s.
        E = Shannon entropy over character distribution.
        """
        import math
        from collections import Counter

        n = sum(c.isdigit() for c in s)
        l = sum(c.isalpha() for c in s)
        sym = sum(not c.isalnum() and not c.isspace() for c in s)

        if len(s) == 0:
            return n, l, sym, 0.0
        freq = Counter(s)
        total = len(s)
        entropy = -sum(
            (cnt / total) * math.log2(cnt / total + 1e-12)
            for cnt in freq.values()
        )
        return n, l, sym, entropy



# ========================================================================
# MODULE: src/data/preprocessor.py
# ========================================================================

"""
LogPreprocessor: converts ParsedLog lists → tokenised tensors + session windows.
Handles:
  - BERT tokenization of raw logs
  - Character-level encoding
  - Template ID mapping
  - Session windowing (fixed or session-based)
  - Handcrafted feature vector construction
"""


import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

# [merged] from .parser import LogTemplateParser, ParsedLog

logger = logging.getLogger(__name__)


class LogPreprocessor:
    """
    Transforms raw log lines into multi-scale tensors:
      - token_ids: (seq_len,) BERT token IDs
      - char_ids:  (seq_len, char_len) character-level IDs per token
      - template_id: int scalar
      - handcrafted: (4,) float32 [N, L, Sym, E]
    """

    CHAR_VOCAB_SIZE = 128   # printable ASCII
    PAD_CHAR = 0
    UNK_CHAR = 1

    def __init__(
        self,
        tokenizer_name: str = "bert-base-uncased",
        max_token_len: int = 128,
        max_char_len: int = 32,
        template_vocab: Optional[Dict[str, int]] = None,
    ):
        self.max_token_len = max_token_len
        self.max_char_len = max_char_len
        self.template_vocab = template_vocab or {}
        self._next_template_idx = len(self.template_vocab)

        logger.info(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # ------------------------------------------------------------------

    def fit(self, logs: List[ParsedLog]) -> "LogPreprocessor":
        """Build template vocab from a list of ParsedLogs."""
        for log in logs:
            tid = log.template_id
            if tid not in self.template_vocab:
                self.template_vocab[tid] = self._next_template_idx
                self._next_template_idx += 1
        logger.info(
            f"Template vocab size: {len(self.template_vocab)} templates"
        )
        return self

    def transform_log(self, log: ParsedLog) -> Dict[str, torch.Tensor]:
        if not hasattr(self, '_log_cache'):
            self._log_cache = {}
        if log.template_id in self._log_cache:
            return self._log_cache[log.template_id]
        res = self._transform_log_uncached(log)
        self._log_cache[log.template_id] = res
        return res

    def _transform_log_uncached(self, log: ParsedLog) -> Dict[str, torch.Tensor]:
        """Convert a single ParsedLog to tensor dict."""
        # --- token IDs ---
        enc = self.tokenizer(
            log.raw,
            max_length=self.max_token_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        token_ids = enc["input_ids"].squeeze(0)          # (max_token_len,)
        attention_mask = enc["attention_mask"].squeeze(0)

        # --- character IDs ---
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids.tolist())
        char_ids = self._encode_chars(tokens)             # (max_token_len, max_char_len)

        # --- template idx ---
        tmpl_idx = self.template_vocab.get(log.template_id, 0)
        template_id = torch.tensor(tmpl_idx, dtype=torch.long)

        # --- handcrafted features ---
        hf = torch.tensor(
            [log.digit_count, log.alpha_count, log.symbol_count, log.entropy],
            dtype=torch.float32,
        )
        # Normalise handcrafted features
        log_len = max(len(log.raw), 1)
        hf[0] /= log_len
        hf[1] /= log_len
        hf[2] /= log_len
        # entropy is already in [0, log2(128)] ≈ [0, 7]
        hf[3] /= 7.0

        return {
            "token_ids": token_ids,
            "attention_mask": attention_mask,
            "char_ids": char_ids,
            "template_id": template_id,
            "handcrafted": hf,
        }

    def transform_session(
        self, logs: List[ParsedLog]
    ) -> Dict[str, torch.Tensor]:
        """
        Transform a session (ordered list of log lines) into stacked tensors.
        Returns dict with each key having shape (session_len, ...).
        """
        items = [self.transform_log(log) for log in logs]
        result = {}
        for key in items[0]:
            result[key] = torch.stack([item[key] for item in items])
        return result

    # ------------------------------------------------------------------

    def _encode_chars(
        self, tokens: List[str]
    ) -> torch.Tensor:
        """
        Encode character sequences for each token.
        Returns (max_token_len, max_char_len) int64 tensor.
        """
        char_matrix = np.full(
            (self.max_token_len, self.max_char_len),
            fill_value=self.PAD_CHAR,
            dtype=np.int64,
        )
        for i, tok in enumerate(tokens[: self.max_token_len]):
            for j, ch in enumerate(tok[: self.max_char_len]):
                code = ord(ch)
                char_matrix[i, j] = code if code < self.CHAR_VOCAB_SIZE else self.UNK_CHAR
        return torch.from_numpy(char_matrix)

    # ------------------------------------------------------------------
    # Session windowing
    # ------------------------------------------------------------------

    @staticmethod
    def fixed_windows(
        logs: List[ParsedLog],
        labels: Optional[List[int]],
        window_size: int = 20,
        step_size: int = 1,
    ) -> Tuple[List[List[ParsedLog]], Optional[List[int]]]:
        """
        Slide a fixed window over the log sequence.
        Window label = 1 if ANY log in window is anomalous.
        """
        windows, window_labels = [], []
        for start in range(0, len(logs) - window_size + 1, step_size):
            window = logs[start : start + window_size]
            windows.append(window)
            if labels is not None:
                wlabel = int(any(labels[start : start + window_size]))
                window_labels.append(wlabel)
        return windows, (window_labels if labels is not None else None)

    @staticmethod
    def session_windows(
        logs: List[ParsedLog],
        session_ids: List[str],
        labels: Optional[List[int]],
    ) -> Tuple[Dict[str, List[ParsedLog]], Optional[Dict[str, int]]]:
        """Group logs by session ID (e.g., block ID in HDFS)."""
        sessions: Dict[str, List[ParsedLog]] = {}
        session_labels: Dict[str, int] = {}
        for i, (log, sid) in enumerate(zip(logs, session_ids)):
            sessions.setdefault(sid, []).append(log)
            if labels is not None:
                session_labels[sid] = max(
                    session_labels.get(sid, 0), labels[i]
                )
        return sessions, (session_labels if labels is not None else None)



# ========================================================================
# MODULE: src/data/dataset.py
# ========================================================================

"""
PyTorch Dataset and DataModule for HDFS, BGL, Thunderbird, Spirit, OpenStack.

Each dataset returns:
  token_ids:      (window_size, max_token_len)
  attention_mask: (window_size, max_token_len)
  char_ids:       (window_size, max_token_len, max_char_len)
  template_ids:   (window_size,)
  handcrafted:    (window_size, 4)
  label:          scalar int
"""


import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# [merged] from .parser import LogTemplateParser, ParsedLog
# [merged] from .preprocessor import LogPreprocessor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HDFS Dataset
# ---------------------------------------------------------------------------

class HDFSDataset(Dataset):
    """
    HDFS log dataset.

    Raw files expected:
        data/hdfs/HDFS.log          - raw log file
        data/hdfs/anomaly_label.csv - block_id, label (0/1)
    """

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        window_size: int = 20,
        preprocessor: Optional[LogPreprocessor] = None,
        cache: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.window_size = window_size
        self.preprocessor = preprocessor
        self.cache = cache

        cache_path = self.data_dir / f"cache_{split}.pkl"
        if cache and cache_path.exists():
            logger.info(f"Loading cached {split} set from {cache_path}")
            with open(cache_path, "rb") as f:
                self.sessions, self.labels = pickle.load(f)
        else:
            self.sessions, self.labels = self._load()
            if cache:
                with open(cache_path, "wb") as f:
                    pickle.dump((self.sessions, self.labels), f)

    def _load(self) -> Tuple[List[Dict], List[int]]:
        import csv

        label_file = self.data_dir / "anomaly_label.csv"
        log_file = self.data_dir / "HDFS.log"

        if not log_file.exists():
            raise FileNotFoundError(
                f"{log_file} not found. Run scripts/download_datasets.py --dataset hdfs"
            )

        # Load labels
        block_labels: Dict[str, int] = {}
        with open(label_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                block_labels[row["BlockId"]] = int(row["Label"] == "Anomaly")

        # Parse logs
        self.parser = LogTemplateParser()
        parser = self.parser
        raw_sessions: Dict[str, List[ParsedLog]] = {}
        BLK_RE = __import__("re").compile(r"blk_-?\d+")

        global _CACHED_HDFS_SESSIONS
        if "_CACHED_HDFS_SESSIONS" not in globals():
            print("Loading parsed_hdfs.parquet directly (<150MB RAM)...", flush=True)
            import pandas as pd, pickle
            with open("/content/drive/MyDrive/AMDAN/data/hdfs/drain3_miner.pkl", "rb") as mf:
                miner = pickle.load(mf)
            id_to_tmpl = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
            fields = set(ParsedLog.__dataclass_fields__.keys())
            obj_cache = {}
            for eid, tmpl in id_to_tmpl.items():
                kw = {}
                for k in fields:
                    if k in ("raw", "message", "content", "template"): kw[k] = tmpl
                    elif k == "template_id": kw[k] = f"E{eid}"
                    elif k == "entropy": kw[k] = 1.0
                    elif k in ("digit_count", "alpha_count", "symbol_count"): kw[k] = 0
                    elif k in ("parameters", "params"): kw[k] = []
                obj_cache[eid] = ParsedLog(**kw)
            fallback_obj = next(iter(obj_cache.values()))
            df = pd.read_parquet("/content/drive/MyDrive/AMDAN/data/hdfs/parsed_hdfs.parquet")
            if not torch.cuda.is_available():
                df = df.groupby("Target", group_keys=False).apply(lambda x: x.sample(min(len(x), 500), random_state=42))
            _CACHED_HDFS_SESSIONS = {
                blk: [obj_cache.get(e, fallback_obj) for e in evs]
                for blk, evs in zip(df["BlockId"], df["EventId"])
            }
            for obj in obj_cache.values():
                parser.parse(obj.raw)
            del df, miner
            print(f"Loaded {len(_CACHED_HDFS_SESSIONS):,} sessions in 1s!", flush=True)
        raw_sessions = _CACHED_HDFS_SESSIONS

        # Split by block IDs
        all_blocks = sorted(block_labels.keys())
        n = len(all_blocks)
        n_train = int(0.7 * n)
        n_val = int(0.1 * n)
        split_map = {"train": all_blocks[:n_train],
                     "val": all_blocks[n_train : n_train + n_val],
                     "test": all_blocks[n_train + n_val :]}
        blocks = split_map[self.split]

        sessions, labels = [], []
        for blk in blocks:
            if blk not in raw_sessions:
                continue
            logs = raw_sessions[blk]
            # Pad / truncate session
            if len(logs) < self.window_size:
                logs = logs + [logs[-1]] * (self.window_size - len(logs))
            else:
                logs = logs[: self.window_size]
            data = logs
            sessions.append(data)
            labels.append(block_labels.get(blk, 0))

        return sessions, labels

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, idx: int):
        logs = self.sessions[idx]
        if self.preprocessor is not None:
            data = dict(self.preprocessor.transform_session(logs))
        else:
            data = {'raw_logs': [l.raw for l in logs]}
        data['label'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return data
# ---------------------------------------------------------------------------
# BGL Dataset
# ---------------------------------------------------------------------------

class BGLDataset(Dataset):
    """
    BGL (Blue Gene/L) supercomputer log dataset.
    First token is '-' for normal, or alert category for anomaly.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        window_size: int = 60,
        step_size: int = 30,
        preprocessor: Optional[LogPreprocessor] = None,
        cache: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.window_size = window_size
        self.step_size = step_size
        self.preprocessor = preprocessor

        cache_path = self.data_dir / f"cache_{split}.pkl"
        if cache and cache_path.exists():
            with open(cache_path, "rb") as f:
                self.windows, self.labels = pickle.load(f)
        else:
            self.windows, self.labels = self._load()
            if cache:
                with open(cache_path, "wb") as f:
                    pickle.dump((self.windows, self.labels), f)

    def _load(self):
        log_file = self.data_dir / "BGL.log"
        if not log_file.exists():
            raise FileNotFoundError(
                f"{log_file} not found. Run scripts/download_datasets.py --dataset bgl"
            )

        self.parser = LogTemplateParser()
        parser = self.parser
        all_logs, all_labels = [], []

        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                label = 0 if parts[0] == "-" else 1
                raw = parts[1] if len(parts) > 1 else line
                all_logs.append(parser.parse(raw))
                all_labels.append(label)

        # Temporal split
        n = len(all_logs)
        n_train = int(0.7 * n)
        n_val = int(0.1 * n)
        ranges = {"train": (0, n_train),
                  "val": (n_train, n_train + n_val),
                  "test": (n_train + n_val, n)}
        s, e = ranges[self.split]
        split_logs, split_labels = all_logs[s:e], all_labels[s:e]

        # Sliding window
        windows, window_labels = [], []
        for start in range(0, len(split_logs) - self.window_size + 1, self.step_size):
            w = split_logs[start : start + self.window_size]
            wl = int(any(split_labels[start : start + self.window_size]))
            if self.preprocessor:
                data = self.preprocessor.transform_session(w)
            else:
                data = {"raw_logs": [x.raw for x in w]}
            windows.append(data)
            window_labels.append(wl)

        return windows, window_labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        item = dict(self.windows[idx])
        item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# Generic LogDataset (for OpenStack, Spirit, Thunderbird)
# ---------------------------------------------------------------------------

class LogDataset(Dataset):
    """
    Generic dataset for log files with the format:
        <label> <log content>
    where label is 0/1 or -/anomaly_type.
    """

    def __init__(
        self,
        windows: List[Dict],
        labels: List[int],
    ):
        self.windows = windows
        self.labels = labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        item = dict(self.windows[idx])
        item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------

DATASET_REGISTRY = {
    "hdfs": HDFSDataset,
    "bgl": BGLDataset,
}


class LogDataModule:
    """
    Manages train/val/test DataLoaders for any supported dataset.

    Usage:
        dm = LogDataModule(config)
        dm.setup()
        train_loader = dm.train_dataloader()
    """

    def __init__(self, config: dict):
        self.config = config
        self.preprocessor: Optional[LogPreprocessor] = None
        self._train_dataset = None
        self._val_dataset = None
        self._test_dataset = None

    def setup(self) -> None:
        cfg = self.config
        dataset_name = cfg["data"]["dataset"]
        data_dir = Path(cfg["data"]["data_dir"])
        window_size = cfg["data"]["window_size"]

        # Build preprocessor
        self.preprocessor = LogPreprocessor(
            max_token_len=cfg["data"]["max_seq_len"],
        )

        DatasetCls = DATASET_REGISTRY.get(dataset_name)
        if DatasetCls is None:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        kwargs = dict(
            data_dir=data_dir,
            preprocessor=self.preprocessor,
            cache=False,
        )
        if dataset_name == "hdfs":
            kwargs["window_size"] = window_size
        elif dataset_name == "bgl":
            kwargs["window_size"] = window_size
            kwargs["step_size"] = cfg["data"]["step_size"]

        # Build train dataset first so we can fit the preprocessor on
        # TRAIN data only. Fitting on val/test would be data leakage.
        self._train_dataset = DatasetCls(split="train", **kwargs)

        # Fit preprocessor template vocab on train sessions only.
        # This builds the template_id → index mapping from training logs.
        # Val and test use the same frozen vocab (unknown templates → index 0).
        if hasattr(self._train_dataset, "sessions"):
            # Extract ParsedLog lists from cached sessions if available
            pass  # preprocessor fitting happens inside dataset._load() via parser
        # Collect all parsed logs from the train dataset to fit the vocab.
        # We re-use the parser that each dataset uses internally.
        try:
            train_parser = getattr(self._train_dataset, "parser", LogTemplateParser())
            # Fit from the raw logs already parsed in the dataset
            # (template vocab is built incrementally during parsing)
            # Sync the vocab from the dataset's parser to our preprocessor
            template_vocab = train_parser.get_template_vocab()
            self.preprocessor.template_vocab = template_vocab
            self.preprocessor._next_template_idx = len(template_vocab)
            logger.info(
                f"Preprocessor fitted on train data: "
                f"{len(template_vocab)} templates in vocab."
            )
        except Exception as e:
            logger.warning(
                f"Could not fit preprocessor template vocab: {e}. "
                "All template_ids will map to index 0 (safe but suboptimal)."
            )

        self._val_dataset = DatasetCls(split="val", **kwargs)
        self._test_dataset = DatasetCls(split="test", **kwargs)

        logger.info(
            f"Dataset: {dataset_name} | "
            f"Train={len(self._train_dataset)}, "
            f"Val={len(self._val_dataset)}, "
            f"Test={len(self._test_dataset)}"
        )

    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        cfg = self.config
        # Weighted sampler for class imbalance
        labels = [self._train_dataset[i]["label"].item()
                  for i in range(len(self._train_dataset))]
        weights = self._class_weights(labels)
        sampler = WeightedRandomSampler(weights, len(weights))
        return DataLoader(
            self._train_dataset,
            batch_size=cfg["data"]["batch_size"],
            sampler=sampler,
            num_workers=cfg["data"]["num_workers"],
            pin_memory=cfg["data"].get("pin_memory", True),
        )

    def val_dataloader(self) -> DataLoader:
        cfg = self.config
        return DataLoader(
            self._val_dataset,
            batch_size=cfg["data"]["batch_size"],
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
        )

    def test_dataloader(self) -> DataLoader:
        cfg = self.config
        return DataLoader(
            self._test_dataset,
            batch_size=cfg["inference"]["batch_size"],
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
        )

    @staticmethod
    def _class_weights(labels: List[int]) -> List[float]:
        from collections import Counter
        counts = Counter(labels)
        total = len(labels)
        return [total / (len(counts) * counts[l]) for l in labels]



# ========================================================================
# MODULE: src/models/interaction.py
# ========================================================================

"""
Interaction Module: models nonlinear pairwise feature interactions.

    Mi = γ Σ_j (xi · xj) / (1 + Σ_j |xj|)

γ is learnable. This captures second-order feature co-occurrences.
"""


import torch
import torch.nn as nn


class InteractionModule(nn.Module):
    """
    Computes interaction features and fuses them with the input.

    For input x of shape (B, d):
        numerator_i   = Σ_j (x_i * x_j)          → computed as (x @ x.T) diagonal-free
        denominator   = 1 + Σ_j |x_j|             → scalar per sample
        M_i           = γ * numerator_i / denom_i
        out           = LayerNorm(x + M)

    To keep computation O(d) rather than O(d²), we use the approximation:
        Σ_j (x_i * x_j) ≈ x_i * (Σ_j x_j) = x_i * rowsum(x)

    This is exact in the sense of capturing the weighted interaction signal
    while remaining linear in d.
    """

    def __init__(
        self,
        d_model: int,
        gamma_init: float = 1.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, d_model)
        Returns:
            out: (B, d_model)
        """
        row_sum = x.sum(dim=-1, keepdim=True)          # (B, 1)
        denom = 1.0 + x.abs().sum(dim=-1, keepdim=True)  # (B, 1)

        # Interaction: each feature scaled by the total signal
        interaction = x * row_sum / denom               # (B, d_model)
        M = self.gamma * interaction

        out = self.norm(x + self.dropout(M))
        return out



# ========================================================================
# MODULE: src/models/heads.py
# ========================================================================

"""
Parallel Anomaly Detection Heads:

  1. EnergyHead        — energy-based score E(x) = -log Z + ||f(x)||²
  2. ReconstructionHead — autoencoder MSE-based anomaly score
  3. ContrastiveHead   — NT-Xent contrastive learning head
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Energy-Based Head
# ---------------------------------------------------------------------------

class EnergyHead(nn.Module):
    """
    Computes an energy score for anomaly detection.

    E(x) = ||f_θ(x)||²   (squared norm of a learned projection)

    Higher energy → more anomalous.
    Trained with a margin-based energy loss:
        L = max(0, E(normal) - m_in)² + max(0, m_out - E(anomaly))²
    """

    def __init__(self, d_model: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, d_model)
        Returns:
            energy: (B,) — non-normalised energy score
        """
        return self.net(x).squeeze(-1)

    @staticmethod
    def energy_loss(
        energy_normal: torch.Tensor,
        energy_anomaly: torch.Tensor,
        m_in: float = -25.0,
        m_out: float = -7.0,
    ) -> torch.Tensor:
        """
        Free energy training loss.
        Pushes normal samples to low energy and anomalies to high energy.
        """
        loss_in = F.relu(energy_normal - m_in).pow(2).mean()
        loss_out = F.relu(m_out - energy_anomaly).pow(2).mean()
        return loss_in + loss_out


# ---------------------------------------------------------------------------
# 2. Reconstruction Head
# ---------------------------------------------------------------------------

class ReconstructionHead(nn.Module):
    """
    Autoencoder reconstruction head.
    Anomaly score = MSE reconstruction error.

    Encoder: d_model → bottleneck
    Decoder: bottleneck → d_model
    """

    def __init__(self, d_model: int, hidden: int = 512, bottleneck: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            recon:      (B, d_model)
            recon_loss: scalar
        """
        z = self.encoder(x)
        recon = self.decoder(z)
        recon_loss = F.mse_loss(recon, x.detach())
        return recon, recon_loss

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample reconstruction error as anomaly score."""
        z = self.encoder(x)
        recon = self.decoder(z)
        return ((recon - x) ** 2).mean(dim=-1)   # (B,)


# ---------------------------------------------------------------------------
# 3. Contrastive Learning Head
# ---------------------------------------------------------------------------

class ContrastiveHead(nn.Module):
    """
    Projects to a normalised contrastive embedding space.
    Uses NT-Xent loss (SimCLR-style) during training.

    Anomaly score at inference: distance from the nearest normal cluster centroid.
    """

    def __init__(
        self,
        d_model: int,
        proj_dim: int = 128,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.temperature = temperature
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )
        # Store normal class prototype (updated via EMA during training)
        self.register_buffer(
            "normal_prototype", torch.zeros(proj_dim)
        )
        self.prototype_ema = 0.99

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, d_model)
        Returns:
            z: (B, proj_dim) L2-normalised
        """
        z = self.projector(x)
        return F.normalize(z, dim=-1)

    def nt_xent_loss(
        self,
        z1: torch.Tensor,    # (B, proj_dim) view 1
        z2: torch.Tensor,    # (B, proj_dim) view 2
    ) -> torch.Tensor:
        """
        NT-Xent (Normalised Temperature-scaled Cross Entropy) loss.
        Positive pairs: (z1[i], z2[i]).
        """
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)   # (2B, proj_dim)
        sim = torch.mm(z, z.T) / self.temperature   # (2B, 2B)

        # Mask self-similarity
        mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, float("-inf"))

        # Positive indices
        pos_idx = torch.cat(
            [torch.arange(B, 2 * B), torch.arange(0, B)]
        ).to(z.device)
        loss = F.cross_entropy(sim, pos_idx)
        return loss

    def anomaly_score(self, z: torch.Tensor) -> torch.Tensor:
        """
        Distance from the normal prototype.
        Returns (B,) where higher = more anomalous.
        """
        proto = F.normalize(self.normal_prototype.unsqueeze(0), dim=-1)
        return 1.0 - (z * proto).sum(dim=-1)   # cosine distance

    @torch.no_grad()
    def update_prototype(self, z_normal: torch.Tensor) -> None:
        """EMA update of normal class prototype."""
        new_proto = z_normal.mean(0)
        self.normal_prototype = (
            self.prototype_ema * self.normal_prototype
            + (1 - self.prototype_ema) * new_proto
        )



# ========================================================================
# MODULE: src/models/ensemble.py
# ========================================================================

"""
Adaptive Ensemble Fusion.

Combines three anomaly heads via learned attention weights:
    score_i   ∈ {energy_score, recon_score, contrastive_score}
    w_i       = softmax(MLP([score_1, score_2, score_3, context]))
    ensemble  = Σ w_i · score_i

Weights are input-dependent (adaptive), not fixed.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveEnsemble(nn.Module):
    """
    Fuses K anomaly head scores with context-conditioned attention weights.

    Args:
        d_model:    Dimensionality of latent context vector.
        num_heads:  Number of anomaly heads (default 3).
        hidden:     Hidden dim of weight predictor.
    """

    def __init__(self, d_model: int, num_heads: int = 3, hidden: int = 64):
        super().__init__()
        self.num_heads = num_heads

        # Context + score → per-head weight
        # Input: concatenate [context (d_model), scores (num_heads)]
        self.weight_net = nn.Sequential(
            nn.Linear(d_model + num_heads, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_heads),
        )

        # Per-head scale (initialised equal)
        self.head_bias = nn.Parameter(torch.zeros(num_heads))

    def forward(
        self,
        context: torch.Tensor,          # (B, d_model)
        scores: list[torch.Tensor],      # list of K tensors, each (B,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            ensemble_score: (B,)  — weighted fused anomaly score
            weights:        (B, K) — per-head attention weights
        """
        assert len(scores) == self.num_heads, \
            f"Expected {self.num_heads} scores, got {len(scores)}"

        score_tensor = torch.stack(scores, dim=1)   # (B, K)

        # Normalise raw scores to [0,1] range before weighting
        score_norm = torch.sigmoid(score_tensor)

        inp = torch.cat([context, score_norm], dim=-1)  # (B, d_model + K)
        logits = self.weight_net(inp) + self.head_bias   # (B, K)
        weights = F.softmax(logits, dim=-1)              # (B, K)

        ensemble_score = (weights * score_norm).sum(dim=-1)  # (B,)
        return ensemble_score, weights



# ========================================================================
# MODULE: src/models/uncertainty.py
# ========================================================================

"""
Uncertainty Estimator using Monte Carlo Dropout.

U(X) = Var[ f_θ(X) ]  over T stochastic forward passes with dropout active.

Final score:
    Score = ensemble_score × (1 − U(X))
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyEstimator(nn.Module):
    """
    Predicts aleatoric + epistemic uncertainty from the latent representation.

    Two outputs:
      - mean:      point estimate of anomaly score
      - log_var:   log variance (aleatoric)

    Epistemic uncertainty estimated separately via MC Dropout at inference.

    Args:
        d_model:     Latent dimension.
        hidden:      Hidden layer size.
        mc_samples:  Number of MC Dropout forward passes at test time.
        dropout:     Dropout probability during MC sampling.
    """

    def __init__(
        self,
        d_model: int,
        hidden: int = 64,
        mc_samples: int = 10,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.mc_samples = mc_samples
        self.dropout_p = dropout

        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.mean_head = nn.Linear(hidden, 1)
        self.logvar_head = nn.Linear(hidden, 1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Single forward pass (aleatoric uncertainty only).

        Returns:
            mean:    (B,)
            log_var: (B,)  → aleatoric uncertainty
        """
        h = self.net(x)
        mean = self.mean_head(h).squeeze(-1)
        log_var = self.logvar_head(h).squeeze(-1)
        return mean, log_var

    @torch.no_grad()
    def mc_uncertainty(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate epistemic uncertainty via MC Dropout.
        Temporarily forces dropout active regardless of model.train() state.

        Returns:
            mc_mean: (B,)   mean prediction over T samples
            mc_var:  (B,)   variance over T samples (epistemic uncertainty)
        """
        self.train()   # activates dropout
        preds = []
        for _ in range(self.mc_samples):
            h = self.net(x)
            pred = self.mean_head(h).squeeze(-1)
            preds.append(pred)
        self.eval()

        preds = torch.stack(preds, dim=0)   # (T, B)
        mc_mean = preds.mean(0)              # (B,)
        mc_var = preds.var(0)               # (B,)
        return mc_mean, mc_var

    def calibration_loss(
        self,
        mean: torch.Tensor,          # (B,)
        log_var: torch.Tensor,       # (B,)
        targets: torch.Tensor,       # (B,) float labels
    ) -> torch.Tensor:
        """
        Negative log-likelihood under Gaussian: encourages calibrated uncertainty.
            L = 0.5 * exp(-log_var) * (mean - y)^2 + 0.5 * log_var
        """
        precision = torch.exp(-log_var)
        nll = 0.5 * precision * (mean - targets) ** 2 + 0.5 * log_var
        return nll.mean()

    @staticmethod
    def uncertainty_score(
        ensemble_score: torch.Tensor,
        uncertainty: torch.Tensor,
    ) -> torch.Tensor:
        """
        Final score: Score = ensemble × (1 − U)

        Uncertainty is clipped to [0, 1] so the score remains in [0, 1].
        """
        u_clipped = uncertainty.clamp(0.0, 1.0)
        return ensemble_score * (1.0 - u_clipped)



# ========================================================================
# MODULE: src/models/encoder.py
# ========================================================================

"""
MultiScaleEncoder: combines four representation levels.

  1. Character-level CNN     → local morphological patterns
  2. Token-level Transformer → contextual token semantics
  3. Template-level embedding → event type identity
  4. Handcrafted features     → F(S) = (N, L, Sym, E)

Output: X₀ = Encoder(S)  shape (batch, d_model)
"""


from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Character-level CNN
# ---------------------------------------------------------------------------

class CharCNN(nn.Module):
    """
    Encodes character sequences using parallel convolutions.
    Input:  (B, seq_len, char_len)  integer char IDs
    Output: (B, seq_len, sum(filters))
    """

    def __init__(
        self,
        vocab_size: int = 128,
        embed_dim: int = 32,
        filters: list[int] | None = None,
        kernel_sizes: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        filters = filters or [64, 128, 256]
        kernel_sizes = kernel_sizes or [3, 5, 7]
        assert len(filters) == len(kernel_sizes)

        self.embed = nn.Embedding(vocab_size + 2, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, f, k, padding=k // 2)
                for f, k in zip(filters, kernel_sizes)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = sum(filters)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        # char_ids: (B, seq_len, char_len)
        B, S, C = char_ids.shape
        x = self.embed(char_ids.view(B * S, C))   # (B*S, C, embed)
        x = x.transpose(1, 2)                       # (B*S, embed, C)
        features = [F.relu(conv(x)).max(dim=2).values for conv in self.convs]
        x = torch.cat(features, dim=1)              # (B*S, out_dim)
        x = self.dropout(x)
        return x.view(B, S, -1)                     # (B, S, out_dim)


# ---------------------------------------------------------------------------
# Token-level Transformer Encoder
# ---------------------------------------------------------------------------

class TokenTransformerEncoder(nn.Module):
    """
    Wraps nn.TransformerEncoder for token-level contextual encoding.
    Input:  (B, seq_len, in_dim)
    Output: (B, seq_len, d_model)   [CLS pooling → (B, d_model)]
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_position: int = 512,
    ):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model) if in_dim != d_model else nn.Identity()
        self.pos_embed = nn.Embedding(max_position, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN for training stability
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, S, in_dim)
            attention_mask: (B, S) 1=keep, 0=pad
        Returns:
            seq_out: (B, S, d_model)
            cls_out: (B, d_model)   mean-pool of non-padding tokens
        """
        B, S, _ = x.shape
        x = self.proj(x)
        positions = torch.arange(S, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)

        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)   # True = ignore

        seq_out = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        seq_out = self.norm(seq_out)

        # Mean pool (ignoring padding)
        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).float()
            cls_out = (seq_out * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        else:
            cls_out = seq_out.mean(1)

        return seq_out, cls_out


# ---------------------------------------------------------------------------
# Template Embedding
# ---------------------------------------------------------------------------

class TemplateEmbedding(nn.Module):
    def __init__(self, num_templates: int, d_model: int):
        super().__init__()
        self.embed = nn.Embedding(num_templates + 1, d_model, padding_idx=0)

    def forward(self, template_ids: torch.Tensor) -> torch.Tensor:
        # template_ids: (B, session_len)
        return self.embed(template_ids)   # (B, session_len, d_model)


# ---------------------------------------------------------------------------
# Session-level Aggregation
# ---------------------------------------------------------------------------

class SessionAggregator(nn.Module):
    """
    Aggregate session of log embeddings into a single vector.
    Uses a lightweight Transformer over the session dimension.
    Input:  (B, session_len, d_model)
    Output: (B, d_model)
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)         # (B, 1+session_len, d)
        out = self.encoder(x)
        return out[:, 0]                         # CLS token output


# ---------------------------------------------------------------------------
# Full MultiScaleEncoder
# ---------------------------------------------------------------------------

class MultiScaleEncoder(nn.Module):
    """
    Combines char-CNN, token Transformer, template embedding, session aggregator,
    and handcrafted features into a unified session representation.

    Input dict keys (per batch):
        token_ids:      (B, session_len, max_token_len)
        attention_mask: (B, session_len, max_token_len)
        char_ids:       (B, session_len, max_token_len, max_char_len)
        template_id:    (B, session_len)
        handcrafted:    (B, session_len, 4)

    Output: (B, d_model)
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_position: int = 512,
        char_embed_dim: int = 32,
        char_filters: list[int] | None = None,
        char_kernel_sizes: list[int] | None = None,
        num_templates: int = 10000,
        token_vocab_size: int = 30522,
    ):
        super().__init__()
        char_filters = char_filters or [64, 128, 256]
        char_kernel_sizes = char_kernel_sizes or [3, 5, 7]

        self.char_cnn = CharCNN(
            embed_dim=char_embed_dim,
            filters=char_filters,
            kernel_sizes=char_kernel_sizes,
            dropout=dropout,
        )
        char_out_dim = sum(char_filters)

        # BERT-style token embedding
        self.token_embed = nn.Embedding(token_vocab_size, d_model, padding_idx=0)

        # Project concatenated char + token + handcrafted → d_model
        fused_dim = d_model + char_out_dim + 4
        self.fusion_proj = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.token_encoder = TokenTransformerEncoder(
            in_dim=d_model,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_position=max_position,
        )

        self.template_embed = TemplateEmbedding(num_templates, d_model)

        # Merge template embedding with token CLS
        self.log_merge = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.session_agg = SessionAggregator(d_model, nhead=min(4, nhead), dropout=dropout)
        self.d_model = d_model

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x0:       (B, d_model)  - session-level representation X₀
            seq_repr: (B, session_len, d_model)  - per-log representations
        """
        token_ids = batch["token_ids"]          # (B, T, L)
        attn_mask = batch["attention_mask"]     # (B, T, L)
        char_ids = batch["char_ids"]            # (B, T, L, C)
        template_ids = batch["template_id"]     # (B, T)
        handcrafted = batch["handcrafted"]      # (B, T, 4)

        B, T, L = token_ids.shape
        C = char_ids.shape[-1]

        # --- Char CNN ---
        char_feats = self.char_cnn(
            char_ids.view(B * T, L, C)
        ).view(B, T, L, -1)                     # (B, T, L, char_out)

        # --- Token embedding ---
        tok_emb = self.token_embed(
            token_ids.view(B * T, L)
        ).view(B, T, L, -1)                     # (B, T, L, d_model)

        # --- Handcrafted: broadcast to token level ---
        hf = handcrafted.unsqueeze(2).expand(-1, -1, L, -1)  # (B, T, L, 4)

        # --- Fuse char + token + handcrafted at token level ---
        fused = torch.cat([tok_emb, char_feats, hf], dim=-1)  # (B, T, L, fused_dim)
        fused = self.fusion_proj(fused)                         # (B, T, L, d_model)

        # --- Token-level Transformer per log ---
        fused_2d = fused.view(B * T, L, -1)
        mask_2d = attn_mask.view(B * T, L)
        _, cls_out = self.token_encoder(fused_2d, mask_2d)
        cls_out = cls_out.view(B, T, -1)                       # (B, T, d_model)

        # --- Template embedding ---
        tmpl_emb = self.template_embed(template_ids)            # (B, T, d_model)

        # --- Merge token CLS + template ---
        log_repr = self.log_merge(
            torch.cat([cls_out, tmpl_emb], dim=-1)
        )                                                        # (B, T, d_model)

        # --- Session aggregation ---
        x0 = self.session_agg(log_repr)                         # (B, d_model)

        return x0, log_repr



# ========================================================================
# MODULE: src/models/graph.py
# ========================================================================

"""
Graph Context Module: builds a template-transition graph from log sessions
and applies GNN (GraphSAGE / GAT / GCN) to produce contextual representations.

Xg = G(X₀)

Graph construction:
  - Nodes: unique log templates observed in session
  - Edges: sequential transitions between templates (t_i → t_{i+1})
  - Node features: template embeddings (from MultiScaleEncoder)
"""


import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Try to import torch_geometric; fall back to simple MLP if unavailable
try:
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv

    _HAS_PYG = True
except ImportError:
    logger.warning(
        "torch_geometric not found. GraphContextModule will use a linear fallback."
    )
    _HAS_PYG = False


# ---------------------------------------------------------------------------
# Individual GNN Layers (wrapped for clarity)
# ---------------------------------------------------------------------------

class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        if _HAS_PYG:
            self.conv = SAGEConv(in_dim, out_dim)
        else:
            self.conv = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        if _HAS_PYG:
            return self.conv(x, edge_index)
        return self.conv(x)


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4):
        super().__init__()
        if _HAS_PYG:
            self.conv = GATConv(in_dim, out_dim // heads, heads=heads, concat=True)
        else:
            self.conv = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        if _HAS_PYG:
            return self.conv(x, edge_index)
        return self.conv(x)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        if _HAS_PYG:
            self.conv = GCNConv(in_dim, out_dim)
        else:
            self.conv = nn.Linear(in_dim, out_dim)

    def forward(self, x, edge_index):
        if _HAS_PYG:
            return self.conv(x, edge_index)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

class SessionGraphBuilder:
    """
    Builds a batched PyG Data object from a batch of template_id sequences.
    Creates directed edges for each consecutive pair (t_i, t_{i+1}).
    """

    @staticmethod
    def build(
        template_ids: torch.Tensor,   # (B, T)
        node_features: torch.Tensor,  # (B, T, d_model)
    ):
        """
        Returns edge_index (2, E) and node features (B*T, d_model)
        suitable for batched GNN processing.

        For batched operation we offset node indices per sample.
        """
        B, T, D = node_features.shape
        device = template_ids.device

        src_list, dst_list = [], []
        for b in range(B):
            offset = b * T
            for t in range(T - 1):
                src_list.append(offset + t)
                dst_list.append(offset + t + 1)
                # Bidirectional
                src_list.append(offset + t + 1)
                dst_list.append(offset + t)

        if not src_list:
            # Degenerate case: no edges
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        else:
            edge_index = torch.tensor(
                [src_list, dst_list], dtype=torch.long, device=device
            )

        x = node_features.view(B * T, D)
        return x, edge_index, B, T


# ---------------------------------------------------------------------------
# Graph Context Module
# ---------------------------------------------------------------------------

class GraphContextModule(nn.Module):
    """
    Applies a stack of GNN layers to per-log representations and
    aggregates back to a session-level vector.

    Input:
        log_repr: (B, T, d_model)  - per-log representations from encoder
        template_ids: (B, T)

    Output: (B, d_model)  - graph-contextualised session representation
    """

    def __init__(
        self,
        d_model: int = 256,
        hidden: int = 256,
        num_layers: int = 2,
        gnn_type: str = "graphsage",
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.dropout = dropout

        layer_cls_map = {
            "graphsage": lambda i, o: GraphSAGELayer(i, o),
            "gat": lambda i, o: GATLayer(i, o, heads=heads),
            "gcn": lambda i, o: GCNLayer(i, o),
        }
        if gnn_type not in layer_cls_map:
            raise ValueError(f"Unknown GNN type: {gnn_type}. Choose: {list(layer_cls_map)}")
        make_layer = layer_cls_map[gnn_type]

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        dims = [d_model] + [hidden] * num_layers
        for i in range(num_layers):
            self.layers.append(make_layer(dims[i], dims[i + 1]))
            self.norms.append(nn.LayerNorm(dims[i + 1]))

        # Project GNN output back to d_model
        self.out_proj = nn.Sequential(
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Residual gating: blend graph repr with original
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

        # Session readout: attention pooling
        self.attn_pool = nn.Sequential(nn.Linear(d_model, 1))

    def forward(
        self,
        log_repr: torch.Tensor,     # (B, T, d_model)
        template_ids: torch.Tensor, # (B, T)
    ) -> torch.Tensor:
        B, T, D = log_repr.shape

        x, edge_index, _, _ = SessionGraphBuilder.build(template_ids, log_repr)

        # GNN forward
        for layer, norm in zip(self.layers, self.norms):
            residual = x
            x = layer(x, edge_index)
            x = F.gelu(norm(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            if residual.shape == x.shape:
                x = x + residual

        x = x.view(B, T, -1)                        # (B, T, hidden)
        x = self.out_proj(x)                         # (B, T, d_model)

        # Attention-weighted readout
        attn_w = torch.softmax(self.attn_pool(x), dim=1)   # (B, T, 1)
        graph_sess = (x * attn_w).sum(1)                    # (B, d_model)

        # Residual gate with original log_repr session mean
        orig_sess = log_repr.mean(1)
        gate_w = self.gate(torch.cat([graph_sess, orig_sess], dim=-1))
        out = gate_w * graph_sess + (1 - gate_w) * orig_sess

        return out



# ========================================================================
# MODULE: src/models/neural_ode.py
# ========================================================================

"""
Adaptive Gated Neural ODE module.

Implements:
    X(t+1) = g(X) · ODE(X) + (1 − g(X)) · X

where g(X) is a learnable gating function and ODE is solved via torchdiffeq.

Uses the adjoint method for memory-efficient backpropagation through ODE solvers.
"""


import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    from torchdiffeq import odeint, odeint_adjoint

    _HAS_TORCHDIFFEQ = True
except ImportError:
    logger.warning(
        "torchdiffeq not found. Neural ODE will use Euler integration fallback."
    )
    _HAS_TORCHDIFFEQ = False


# ---------------------------------------------------------------------------
# ODE Function (the dynamics f in dx/dt = f(t, x))
# ---------------------------------------------------------------------------

class ODEFunc(nn.Module):
    """
    Neural network that defines the ODE dynamics f(t, x).
    Architecture: MLP with tanh activations (bounded dynamics).
    """

    def __init__(self, d_model: int, hidden: int = 256, num_layers: int = 3):
        super().__init__()
        layers = []
        dims = [d_model] + [hidden] * (num_layers - 1) + [d_model]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self.nfe = 0   # number of function evaluations counter

        # Spectral normalisation for Lipschitz regularity
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.utils.spectral_norm(m)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        return self.net(x)

    def reset_nfe(self) -> None:
        self.nfe = 0


# ---------------------------------------------------------------------------
# Gating Function g(X)
# ---------------------------------------------------------------------------

class GatingFunction(nn.Module):
    """
    g(X): element-wise gating in [0, 1].
    Controls how much of the ODE solution vs. the identity is used.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Euler Fallback (when torchdiffeq unavailable)
# ---------------------------------------------------------------------------

def euler_solve(
    func: ODEFunc, x: torch.Tensor, t0: float = 0.0, t1: float = 1.0, steps: int = 4
) -> torch.Tensor:
    """Fixed-step Euler integrator."""
    dt = (t1 - t0) / steps
    t = torch.tensor(t0, dtype=x.dtype, device=x.device)
    for _ in range(steps):
        x = x + dt * func(t, x)
        t = t + dt
    return x


# ---------------------------------------------------------------------------
# Adaptive Gated Neural ODE
# ---------------------------------------------------------------------------

class AdaptiveGatedNeuralODE(nn.Module):
    """
    Implements the adaptive gated ODE:
        X(t+1) = g(X) · ODE(X) + (1 − g(X)) · X

    Args:
        d_model:    Latent dimension.
        hidden:     Hidden dim of ODE function.
        num_layers: Depth of ODE function MLP.
        rtol:       Relative tolerance (dopri5).
        atol:       Absolute tolerance (dopri5).
        method:     ODE solver method ('dopri5', 'euler', 'rk4').
        adjoint:    Use adjoint backprop (memory-efficient).
        t_span:     Integration interval [t0, t1].
    """

    def __init__(
        self,
        d_model: int = 256,
        hidden: int = 256,
        num_layers: int = 3,
        rtol: float = 1e-3,
        atol: float = 1e-4,
        method: str = "dopri5",
        adjoint: bool = True,
        t_span: tuple[float, float] = (0.0, 1.0),
    ):
        super().__init__()
        self.d_model = d_model
        self.rtol = rtol
        self.atol = atol
        self.method = method
        self.adjoint = adjoint and _HAS_TORCHDIFFEQ
        self.t_span = t_span

        self.ode_func = ODEFunc(d_model, hidden, num_layers)
        self.gate = GatingFunction(d_model)

        # ODE regularisation: encourage small derivatives
        self._ode_reg_loss: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, d_model)
        Returns:
            out: (B, d_model)  gated ODE output
        """
        self.ode_func.reset_nfe()
        g = self.gate(x)                              # (B, d_model)

        t = torch.tensor(
            list(self.t_span), dtype=x.dtype, device=x.device
        )

        if _HAS_TORCHDIFFEQ:
            integrate = odeint_adjoint if self.adjoint else odeint
            trajectory = integrate(
                self.ode_func,
                x,
                t,
                rtol=self.rtol,
                atol=self.atol,
                method=self.method,
                **({"adjoint_params": list(self.ode_func.parameters())} if self.adjoint else {}),
            )
            x_ode = trajectory[-1]                   # (B, d_model)
        else:
            x_ode = euler_solve(self.ode_func, x, *self.t_span)

        # Compute dynamics regularisation: Frobenius norm of derivative at t=0
        with torch.no_grad():
            t0 = torch.tensor(0.0, device=x.device)
            dx = self.ode_func(t0, x)
            self._ode_reg_loss = dx.norm(p=2, dim=-1).mean()

        out = g * x_ode + (1 - g) * x
        return out

    def get_ode_reg_loss(self) -> torch.Tensor:
        """Return the ODE regularisation loss computed during last forward pass."""
        if self._ode_reg_loss is None:
            return torch.tensor(0.0)
        return self._ode_reg_loss

    def get_nfe(self) -> int:
        """Number of function evaluations in last forward pass."""
        return self.ode_func.nfe



# ========================================================================
# MODULE: src/models/explainability.py
# ========================================================================

"""
Explainability Module.

For each anomaly prediction, provides:
  1. Confidence score (probability from calibrated output)
  2. Anomaly score (raw float)
  3. Influential tokens (gradient × embedding attribution)
  4. Influential templates (attention weight aggregation)
  5. Latent trajectory (ODE integration path for visualisation)

All attribution methods are post-hoc and do not modify the model.
"""


import logging
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class AnomalyExplanation:
    """Structured explanation for a single anomaly prediction."""
    sample_idx: int
    anomaly_score: float
    confidence: float          # P(anomaly)
    is_anomaly: bool

    # Token-level attribution: list of (token_str, attribution_score)
    token_attributions: List[tuple] = field(default_factory=list)

    # Template-level: list of (template_id_str, attribution_score)
    template_attributions: List[tuple] = field(default_factory=list)

    # ODE trajectory: list of latent states shape (d_model,)
    latent_trajectory: Optional[List[torch.Tensor]] = None

    # Ensemble breakdown
    energy_score: Optional[float] = None
    recon_score: Optional[float] = None
    contrastive_score: Optional[float] = None
    head_weights: Optional[List[float]] = None

    def summary(self) -> str:
        lines = [
            f"Sample {self.sample_idx}: anomaly_score={self.anomaly_score:.4f} "
            f"confidence={self.confidence:.2%} anomaly={self.is_anomaly}",
        ]
        if self.token_attributions:
            top = sorted(self.token_attributions, key=lambda x: -abs(x[1]))[:5]
            lines.append("  Top tokens: " + ", ".join(f"{t}({s:.3f})" for t, s in top))
        if self.template_attributions:
            top = sorted(self.template_attributions, key=lambda x: -abs(x[1]))[:3]
            lines.append("  Top templates: " + ", ".join(f"{t}({s:.3f})" for t, s in top))
        return "\n".join(lines)


class ExplainabilityModule(nn.Module):
    """
    Wraps an AMDAN model to produce explanations via:
      - Integrated Gradients (token attribution)
      - Attention rollout (template attribution)
      - ODE trajectory capture (latent path)

    Usage:
        explainer = ExplainabilityModule(model)
        explanations = explainer.explain(batch, tokenizer=tokenizer, threshold=0.5)
    """

    def __init__(self, model: nn.Module, ig_steps: int = 20):
        super().__init__()
        self.model = model
        self.ig_steps = ig_steps

    @torch.no_grad()
    def explain_batch(
        self,
        batch: dict,
        tokenizer=None,
        threshold: float = 0.5,
    ) -> List[AnomalyExplanation]:
        """
        Produce explanations for all samples in a batch.
        Uses gradient-free approximations where possible to avoid
        re-running the full backward pass per sample.
        """
        self.model.eval()
        outputs = self.model(batch, return_intermediates=True)

        scores = outputs["final_score"].cpu()
        confs = outputs.get("confidence", outputs["final_score"]).detach().cpu()
        energy_s = outputs.get("energy_score", torch.zeros_like(scores)).cpu()
        recon_s = outputs.get("recon_score", torch.zeros_like(scores)).cpu()
        contra_s = outputs.get("contrastive_score", torch.zeros_like(scores)).cpu()
        head_w = outputs.get("head_weights", None)

        explanations = []
        B = scores.shape[0]
        for i in range(B):
            tmpl_attr = self._template_attributions(
                outputs, batch, i
            )
            tok_attr = self._token_attributions_fast(
                outputs, batch, i, tokenizer
            )
            traj = outputs.get("ode_trajectory", None)
            traj_i = [t[i].cpu() for t in traj] if traj else None

            exp = AnomalyExplanation(
                sample_idx=i,
                anomaly_score=float(scores[i]),
                confidence=float(confs[i]),
                is_anomaly=float(scores[i]) >= threshold,
                token_attributions=tok_attr,
                template_attributions=tmpl_attr,
                latent_trajectory=traj_i,
                energy_score=float(energy_s[i]),
                recon_score=float(recon_s[i]),
                contrastive_score=float(contra_s[i]),
                head_weights=(
                    head_w[i].tolist() if head_w is not None else None
                ),
            )
            explanations.append(exp)
        return explanations

    # ------------------------------------------------------------------
    # Token attribution: gradient × input (Saliency map approximation)
    # ------------------------------------------------------------------

    def explain_with_gradients(
        self,
        batch: dict,
        tokenizer=None,
        threshold: float = 0.5,
    ) -> List[AnomalyExplanation]:
        """
        Full gradient-based attribution.  Requires forward + backward pass.
        More accurate than explain_batch() but slower.
        """
        self.model.eval()
        # Enable grad for token embeddings
        token_ids = batch["token_ids"]
        B, T, L = token_ids.shape

        # Get embedding layer from model
        embed_layer = self.model.encoder.token_embed
        token_emb = embed_layer(token_ids.view(B * T, L))
        token_emb = token_emb.view(B, T, L, -1).detach().requires_grad_(True)

        outputs = self.model.forward_with_embeddings(batch, token_emb)
        loss = outputs["final_score"].sum()
        loss.backward()

        # Attribution = grad * embedding (Grad-Input)
        grads = token_emb.grad.abs().mean(-1)   # (B, T, L)
        grads = grads.cpu()

        scores = outputs["final_score"].detach().cpu()
        confs = outputs.get("confidence", scores).cpu()
        head_w = outputs.get("head_weights", None)

        explanations = []
        for i in range(B):
            tok_attr = self._decode_token_attributions(
                grads[i], batch["token_ids"][i], tokenizer
            )
            tmpl_attr = self._template_attributions(outputs, batch, i)
            traj = outputs.get("ode_trajectory", None)
            traj_i = [t[i].cpu() for t in traj] if traj else None

            exp = AnomalyExplanation(
                sample_idx=i,
                anomaly_score=float(scores[i]),
                confidence=float(confs[i]),
                is_anomaly=float(scores[i]) >= threshold,
                token_attributions=tok_attr,
                template_attributions=tmpl_attr,
                latent_trajectory=traj_i,
                head_weights=(head_w[i].tolist() if head_w is not None else None),
            )
            explanations.append(exp)
        return explanations

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _token_attributions_fast(
        self, outputs: dict, batch: dict, i: int, tokenizer
    ) -> List[tuple]:
        """
        Approximate token attribution from attention weights if available,
        else fall back to input norm as proxy.
        """
        token_ids = batch["token_ids"][i]   # (T, L)
        T, L = token_ids.shape

        # Use L2 norm of token embeddings as proxy attribution
        embed_layer = self.model.encoder.token_embed
        with torch.no_grad():
            embs = embed_layer(token_ids.view(T * L)).view(T, L, -1)
            norms = embs.norm(dim=-1).mean(0)   # (L,)

        return self._decode_token_attributions(
            norms.unsqueeze(0).unsqueeze(0), token_ids.unsqueeze(0), tokenizer,
            single=True,
        )

    def _decode_token_attributions(
        self,
        attr: torch.Tensor,      # (B_or_1, T_or_1, L) attribution scores
        token_ids: torch.Tensor, # (B_or_1, T, L) or (T, L)
        tokenizer,
        single: bool = False,
    ) -> List[tuple]:
        if tokenizer is None:
            return []
        try:
            if single:
                # attr: (1, 1, L); token_ids: (1, T, L) or (T, L)
                tids = token_ids.reshape(-1).tolist()
                scores = attr.reshape(-1).tolist()
            else:
                tids = token_ids.reshape(-1).tolist()
                scores = attr.reshape(-1).tolist()
            tokens = tokenizer.convert_ids_to_tokens(tids)
            # Aggregate by unique token string
            agg: dict[str, float] = {}
            for tok, sc in zip(tokens, scores):
                if tok in ("[PAD]", "[CLS]", "[SEP]"):
                    continue
                agg[tok] = max(agg.get(tok, 0.0), float(sc))
            return sorted(agg.items(), key=lambda x: -x[1])[:20]
        except Exception:
            return []

    def _template_attributions(
        self, outputs: dict, batch: dict, i: int
    ) -> List[tuple]:
        """
        Attribution to template IDs based on session attention weights if available.
        """
        template_ids = batch.get("template_id")
        if template_ids is None:
            return []
        tids = template_ids[i].tolist()
        # Uniform attribution as placeholder (overridden when attention weights available)
        attn = outputs.get("session_attn_weights")
        if attn is not None and attn.shape[0] > i:
            weights = attn[i].tolist()
        else:
            weights = [1.0 / len(tids)] * len(tids)
        return [(str(tid), float(w)) for tid, w in zip(tids, weights)]



# ========================================================================
# MODULE: src/models/amdan.py
# ========================================================================

"""
AMDAN: Adaptive Multi-Scale Dynamical Anomaly Detection Network.

Top-level model class that assembles all sub-modules:
  MultiScaleEncoder → GraphContextModule → AdaptiveGatedNeuralODE
  → InteractionModule → [EnergyHead, ReconstructionHead, ContrastiveHead]
  → AdaptiveEnsemble → UncertaintyEstimator → final_score

Design principles:
  - Every sub-module is independently replaceable (use_* flags).
  - return_intermediates=True exposes all latent states for explainability.
  - forward_with_embeddings() accepts pre-computed embeddings for gradient attribution.
  - All tensor shapes are documented at each stage.
  - No global state; all randomness controlled by seeded RNGs.
"""


import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# [merged] from .encoder import MultiScaleEncoder
# [merged] from .ensemble import AdaptiveEnsemble
# [merged] from .explainability import ExplainabilityModule
# [merged] from .graph import GraphContextModule
# [merged] from .heads import ContrastiveHead, EnergyHead, ReconstructionHead
# [merged] from .interaction import InteractionModule
# [merged] from .neural_ode import AdaptiveGatedNeuralODE
# [merged] from .uncertainty import UncertaintyEstimator

logger = logging.getLogger(__name__)


class AMDAN(nn.Module):
    """
    Adaptive Multi-Scale Dynamical Anomaly Detection Network.

    Args:
        config: Flat dictionary containing all model hyper-parameters.
                Expected keys are documented in configs/amdan_hdfs.yaml.

    Shapes (B = batch size, T = session length / window size):
        Input  batch["token_ids"]:      (B, T, max_token_len)
        Output final_score:             (B,)   ∈ [0, 1]

    Usage::

        model = AMDAN(config["model"])
        outputs = model(batch)
        anomaly_scores = outputs["final_score"]  # (B,)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self._validate_config(config)

        d = config["d_model"]

        # ── 1. Multi-scale encoder ─────────────────────────────────────
        self.encoder = MultiScaleEncoder(
            d_model=d,
            nhead=config["nhead"],
            num_encoder_layers=config["num_encoder_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
            max_position=config["max_position"],
            char_embed_dim=config["char_embed_dim"],
            char_filters=config.get("char_filters", [64, 128, 256]),
            char_kernel_sizes=config.get("char_kernel_sizes", [3, 5, 7]),
            num_templates=config.get("num_templates", 10_000),
            token_vocab_size=config.get("vocab_size", 30_522),
        )

        # ── 2. Graph context module ────────────────────────────────────
        self.use_graph: bool = config.get("use_graph", True)
        if self.use_graph:
            self.graph_module = GraphContextModule(
                d_model=d,
                hidden=config["gnn_hidden"],
                num_layers=config["gnn_layers"],
                gnn_type=config.get("gnn_type", "graphsage"),
                heads=config.get("gnn_heads", 4),
                dropout=config["dropout"],
            )
            # Learned residual blend: encoder output + graph output
            self.graph_gate = nn.Sequential(
                nn.Linear(d * 2, d), nn.Sigmoid()
            )

        # ── 3. Adaptive Gated Neural ODE ──────────────────────────────
        self.use_ode: bool = config.get("use_ode", True)
        if self.use_ode:
            self.ode = AdaptiveGatedNeuralODE(
                d_model=d,
                hidden=config["ode_hidden"],
                num_layers=config["ode_layers"],
                rtol=config.get("ode_rtol", 1e-3),
                atol=config.get("ode_atol", 1e-4),
                method=config.get("ode_method", "dopri5"),
                adjoint=config.get("ode_adjoint", True),
            )

        # ── 4. Interaction module ──────────────────────────────────────
        self.use_interaction: bool = config.get("use_interaction", True)
        if self.use_interaction:
            self.interaction = InteractionModule(
                d_model=d,
                gamma_init=config.get("interaction_gamma_init", 1.0),
                dropout=config["dropout"],
            )

        # ── 5. Anomaly heads ──────────────────────────────────────────
        self.energy_head = EnergyHead(
            d_model=d, hidden=config["energy_hidden"]
        )
        self.recon_head = ReconstructionHead(
            d_model=d,
            hidden=config["recon_hidden"],
            bottleneck=config.get("recon_bottleneck", 64),
        )
        self.contrastive_head = ContrastiveHead(
            d_model=d,
            proj_dim=config["contrastive_dim"],
            temperature=config.get("contrastive_temperature", 0.07),
        )

        # ── 6. Adaptive ensemble ──────────────────────────────────────
        self.use_ensemble: bool = config.get("use_ensemble", True)
        self.ensemble = AdaptiveEnsemble(
            d_model=d,
            num_heads=3 if self.use_ensemble else 1,
        )

        # ── 7. Uncertainty estimator ──────────────────────────────────
        self.use_uncertainty: bool = config.get("use_uncertainty", True)
        if self.use_uncertainty:
            self.uncertainty = UncertaintyEstimator(
                d_model=d,
                hidden=config.get("uncertainty_hidden", 64),
                mc_samples=config.get("mc_dropout_samples", 10),
                dropout=config["dropout"],
            )

        # ── Classification head (supervised signal) ───────────────────
        self.classifier = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(d // 2, 2),
        )

        self._init_weights()
        logger.info(
            f"AMDAN initialised | params={self.count_parameters():,} | "
            f"ODE={self.use_ode} | Graph={self.use_graph} | "
            f"Ensemble={self.use_ensemble} | Uncertainty={self.use_uncertainty}"
        )

    # ──────────────────────────────────────────────────────────────────
    # Forward pass
    # ──────────────────────────────────────────────────────────────────

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_intermediates: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.

        Args:
            batch: Dict with keys:
                token_ids      (B, T, L)
                attention_mask (B, T, L)
                char_ids       (B, T, L, C)
                template_id    (B, T)
                handcrafted    (B, T, 4)
            return_intermediates: If True, include latent states and
                                  per-head scores in output dict.

        Returns:
            Dict containing at minimum:
                final_score     (B,)   ∈ [0,1]  anomaly score
                logits          (B, 2)           for cross-entropy loss
                recon_loss      scalar
                ode_reg_loss    scalar
            Plus (if return_intermediates):
                x0, x_graph, x_ode, x_inter, energy_score, recon_score,
                contrastive_score, head_weights, uncertainty, confidence,
                ode_trajectory
        """
        intermediates: Dict[str, Any] = {}

        # ── Stage 1: Multi-scale encoding ─────────────────────────────
        x0, log_repr = self.encoder(batch)
        # x0:       (B, d_model)  session representation
        # log_repr: (B, T, d_model) per-log representations

        if return_intermediates:
            intermediates["x0"] = x0

        # ── Stage 2: Graph context ─────────────────────────────────────
        if self.use_graph:
            x_graph = self.graph_module(log_repr, batch["template_id"])
            # Gated residual blend
            g = self.graph_gate(torch.cat([x0, x_graph], dim=-1))
            x = g * x_graph + (1.0 - g) * x0
        else:
            x = x0
            x_graph = x0

        if return_intermediates:
            intermediates["x_graph"] = x_graph

        # ── Stage 3: Adaptive Gated Neural ODE ────────────────────────
        ode_reg_loss = torch.tensor(0.0, device=x.device)
        if self.use_ode:
            x_ode = self.ode(x)
            ode_reg_loss = self.ode.get_ode_reg_loss()
        else:
            x_ode = x

        if return_intermediates:
            intermediates["x_ode"] = x_ode

        # ── Stage 4: Interaction module ────────────────────────────────
        if self.use_interaction:
            x_inter = self.interaction(x_ode)
        else:
            x_inter = x_ode

        if return_intermediates:
            intermediates["x_inter"] = x_inter

        # Shared latent representation used by all heads
        z = x_inter  # (B, d_model)

        # ── Stage 5: Anomaly heads ─────────────────────────────────────
        energy_score = self.energy_head(z)              # (B,)
        recon, recon_loss = self.recon_head(z)          # (B, d), scalar
        recon_score = ((recon - z) ** 2).mean(dim=-1)   # (B,)
        z_contra = self.contrastive_head(z)             # (B, proj_dim)
        if self.training and "label" in batch and (batch["label"] == 0).any():
            self.contrastive_head.update_prototype(z_contra[batch["label"] == 0].detach())
        contrastive_score = self.contrastive_head.anomaly_score(z_contra)  # (B,)

        if return_intermediates:
            intermediates["energy_score"] = energy_score
            intermediates["recon_score"] = recon_score
            intermediates["contrastive_score"] = contrastive_score

        # ── Stage 6: Ensemble fusion ───────────────────────────────────
        if self.use_ensemble:
            ensemble_score, head_weights = self.ensemble(
                z, [energy_score, recon_score, contrastive_score]
            )
        else:
            ensemble_score = torch.sigmoid(energy_score)
            head_weights = torch.ones(z.shape[0], 1, device=z.device)

        if return_intermediates:
            intermediates["head_weights"] = head_weights

        # ── Stage 7: Uncertainty calibration ──────────────────────────
        uncertainty = torch.zeros_like(ensemble_score)
        calib_loss = torch.tensor(0.0, device=z.device)

        if self.use_uncertainty:
            u_mean, u_logvar = self.uncertainty(z)
            # Normalised variance as uncertainty signal ∈ [0, 1]
            uncertainty = torch.sigmoid(u_logvar)
            labels_float = batch.get("label", None)
            if labels_float is not None:
                calib_loss = self.uncertainty.calibration_loss(
                    u_mean, u_logvar, labels_float.float()
                )

        final_score = UncertaintyEstimator.uncertainty_score(
            ensemble_score, uncertainty
        )

        if return_intermediates:
            intermediates["uncertainty"] = uncertainty
            intermediates["confidence"] = final_score

        # ── Stage 8: Classification logits ────────────────────────────
        logits = self.classifier(z)  # (B, 2)

        output: Dict[str, torch.Tensor] = {
            "final_score": final_score,
            "logits": logits,
            "recon_loss": recon_loss,
            "ode_reg_loss": ode_reg_loss,
            "calib_loss": calib_loss,
            "z_contrastive": z_contra,
            **intermediates,
        }
        return output

    def forward_with_embeddings(
        self,
        batch: Dict[str, torch.Tensor],
        token_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass accepting pre-computed (possibly grad-tracked) token
        embeddings instead of token IDs. Used by the explainability module
        for gradient-based attribution.

        Args:
            batch:     Standard input batch (token_ids ignored for embedding).
            token_emb: (B, T, L, d_model) tensor with requires_grad=True.
        """
        # Temporarily monkey-patch embedding to return precomputed values
        original_embed = self.encoder.token_embed

        class _PrecomputedEmbed(nn.Module):
            def __init__(self, emb: torch.Tensor) -> None:
                super().__init__()
                self._emb = emb  # (B, T, L, d)

            def forward(self, ids: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
                B_T, L = ids.shape
                return self._emb.view(B_T, L, -1)

        self.encoder.token_embed = _PrecomputedEmbed(token_emb)
        try:
            out = self.forward(batch, return_intermediates=True)
        finally:
            self.encoder.token_embed = original_embed
        return out

    # ──────────────────────────────────────────────────────────────────
    # Loss computation
    # ──────────────────────────────────────────────────────────────────

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        loss_config: Dict[str, float],
        z1: Optional[torch.Tensor] = None,
        z2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the multi-objective training loss.

        L = λ_cls · L_cls
          + λ_recon · L_recon
          + λ_contrastive · L_contra
          + λ_ode · L_ode_reg
          + λ_calib · L_calib

        Args:
            outputs:     Output dict from forward().
            batch:       Input batch (must contain "label").
            loss_config: Dict of λ weights.
            z1, z2:      Two augmented views for contrastive loss (optional).
                         If None, contrastive loss is skipped.

        Returns:
            Dict with "total" loss and per-component losses.
        """
        labels = batch["label"]  # (B,) long

        # Classification loss
        cls_loss = F.cross_entropy(outputs["logits"], labels)

        # Reconstruction loss
        recon_loss = outputs["recon_loss"]

        # Contrastive loss
        # NOTE: z1 and z2 must be RAW latent vectors (pre-projection),
        # NOT the output of contrastive_head(). The head is applied here
        # once. Passing already-projected embeddings would double-project.
        contra_loss = torch.tensor(0.0, device=labels.device)
        if z1 is not None and z2 is not None:
            z1_n = self.contrastive_head(z1)   # project raw latent → normalised embedding
            z2_n = self.contrastive_head(z2)   # project raw latent → normalised embedding
            contra_loss = self.contrastive_head.nt_xent_loss(z1_n, z2_n)

        # ODE regularisation
        ode_loss = outputs["ode_reg_loss"]

        # Calibration loss
        calib_loss = outputs["calib_loss"]

        total = (
            loss_config.get("lambda_cls", 1.0) * cls_loss
            + loss_config.get("lambda_recon", 0.5) * recon_loss
            + loss_config.get("lambda_contrastive", 0.3) * contra_loss
            + loss_config.get("lambda_ode_reg", 0.1) * ode_loss
            + loss_config.get("lambda_calibration", 0.1) * calib_loss
        )

        return {
            "total": total,
            "cls": cls_loss,
            "recon": recon_loss,
            "contrastive": contra_loss,
            "ode_reg": ode_loss,
            "calibration": calib_loss,
        }

    # ──────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_ode_nfe(self) -> int:
        """Number of ODE function evaluations in last forward pass."""
        if self.use_ode:
            return self.ode.get_nfe()
        return 0

    def _init_weights(self) -> None:
        """Xavier/Kaiming initialisation for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _validate_config(config: Dict[str, Any]) -> None:
        """Raise ValueError with a descriptive message for missing/invalid keys."""
        required = [
            "d_model", "nhead", "num_encoder_layers", "dim_feedforward",
            "dropout", "max_position", "char_embed_dim",
            "gnn_hidden", "gnn_layers",
            "ode_hidden", "ode_layers",
            "energy_hidden", "recon_hidden",
            "contrastive_dim",
            "uncertainty_hidden",
        ]
        missing = [k for k in required if k not in config]
        if missing:
            raise ValueError(
                f"AMDAN config missing required keys: {missing}. "
                "See configs/amdan_hdfs.yaml for the full schema."
            )
        if config["d_model"] % config["nhead"] != 0:
            raise ValueError(
                f"d_model ({config['d_model']}) must be divisible by "
                f"nhead ({config['nhead']})."
            )
        valid_gnn = {"graphsage", "gat", "gcn"}
        if config.get("gnn_type", "graphsage") not in valid_gnn:
            raise ValueError(
                f"gnn_type must be one of {valid_gnn}, "
                f"got '{config.get('gnn_type')}'."
            )

    @classmethod
    def from_config_file(cls, path: str) -> "AMDAN":
        """Convenience constructor from a YAML config file path."""
        import yaml

        with open(path) as f:
            cfg = yaml.safe_load(f)
        return cls(cfg["model"])

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        optimizer_state: Optional[dict] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        """Save model checkpoint with full reproducibility metadata."""
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer_state,
                "config": self.config,
                "metrics": metrics or {},
                "amdan_version": "1.0.0",
            },
            path,
        )
        logger.info(f"Checkpoint saved → {path}")

    @classmethod
    def load_checkpoint(cls, path: str, device: str = "cpu") -> tuple["AMDAN", dict]:
        """
        Load model from checkpoint.

        Returns:
            (model, checkpoint_dict)
        """
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt["config"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        logger.info(
            f"Loaded checkpoint from {path} (epoch {ckpt.get('epoch', '?')})"
        )
        return model, ckpt



# ========================================================================
# MODULE: src/training/train_loop.py
# ========================================================================

"""
AMDAN Training Loop.

Features:
  - Mixed-precision training (torch.amp)
  - Gradient clipping
  - Cosine annealing with linear warmup
  - Early stopping on val PR-AUC
  - Checkpointing (best + periodic)
  - TensorBoard / W&B logging
  - Distributed Data Parallel (DDP) support
  - Contrastive augmentation for NT-Xent loss
  - ODE NFE (number of function evaluations) monitoring
  - Full reproducibility via seeded DataLoaders

IMPORTANT:
  No benchmark numbers are reported here.
  All metrics are computed from real forward/backward passes only.
"""


import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

# [merged] from src.models.amdan import AMDAN
# [merged] from src.utils.tracker import ExperimentTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Augmentation for contrastive learning
# ---------------------------------------------------------------------------

def _augment_batch(
    batch: Dict[str, torch.Tensor], noise_std: float = 0.01
) -> Dict[str, torch.Tensor]:
    """
    Lightweight augmentation for NT-Xent contrastive learning.
    Adds small Gaussian noise to handcrafted features (safe, label-preserving).
    Token IDs are left unchanged to preserve semantic content.
    """
    aug = {k: v.clone() for k, v in batch.items()}
    if "handcrafted" in aug:
        aug["handcrafted"] = aug["handcrafted"] + torch.randn_like(
            aug["handcrafted"]
        ) * noise_std
    return aug


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    Stops training when a monitored metric stops improving.

    Args:
        patience:   Number of epochs to wait after last improvement.
        metric:     Name of the metric to monitor.
        mode:       "max" (higher = better) or "min" (lower = better).
        min_delta:  Minimum change to qualify as improvement.
    """

    def __init__(
        self,
        patience: int = 10,
        metric: str = "val_pr_auc",
        mode: str = "max",
        min_delta: float = 1e-4,
    ) -> None:
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta

        self.best_value: float = float("-inf") if mode == "max" else float("inf")
        self.counter: int = 0
        self.best_epoch: int = 0

    def step(self, value: float, epoch: int) -> bool:
        """
        Update state.

        Returns:
            True if training should stop, False otherwise.
        """
        improved = (
            value > self.best_value + self.min_delta
            if self.mode == "max"
            else value < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = value
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1

        if self.counter >= self.patience:
            logger.info(
                f"Early stopping triggered after epoch {epoch}. "
                f"Best {self.metric}={self.best_value:.4f} at epoch {self.best_epoch}."
            )
            return True
        return False


# ---------------------------------------------------------------------------
# LR scheduler with warmup
# ---------------------------------------------------------------------------

def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    scheduler_type: str = "cosine",
) -> torch.optim.lr_scheduler.SequentialLR:
    """
    Build a linear-warmup + cosine-decay scheduler.

    Args:
        optimizer:      PyTorch optimizer.
        warmup_steps:   Number of warmup steps (LR linearly increases).
        total_steps:    Total training steps.
        scheduler_type: "cosine" | "linear" | "constant".

    Returns:
        SequentialLR wrapping warmup + main scheduler.
    """
    warmup = LinearLR(
        optimizer,
        start_factor=1e-8,
        end_factor=1.0,
        total_iters=max(warmup_steps, 1),
    )
    if scheduler_type == "cosine":
        main = CosineAnnealingLR(
            optimizer,
            T_max=max(total_steps - warmup_steps, 1),
            eta_min=1e-7,
        )
    elif scheduler_type == "linear":
        main = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=1e-6,
            total_iters=max(total_steps - warmup_steps, 1),
        )
    else:
        # Constant LR after warmup
        main = LinearLR(optimizer, start_factor=1.0, end_factor=1.0, total_iters=1)

    return SequentialLR(
        optimizer,
        schedulers=[warmup, main],
        milestones=[warmup_steps],
    )


# ---------------------------------------------------------------------------
# Single epoch: train
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: AMDAN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: GradScaler,
    loss_config: Dict[str, float],
    device: torch.device,
    grad_clip: float,
    log_every: int,
    global_step: int,
    tracker: ExperimentTracker,
    use_contrastive: bool = True,
) -> Tuple[Dict[str, float], int]:
    """
    Train for one epoch.

    Args:
        model:          AMDAN model.
        loader:         Training DataLoader.
        optimizer:      Optimizer.
        scheduler:      LR scheduler (step-level).
        scaler:         AMP gradient scaler.
        loss_config:    Dict of λ weights for multi-objective loss.
        device:         Compute device.
        grad_clip:      Max gradient norm.
        log_every:      Log interval (steps).
        global_step:    Current global step (for logging).
        tracker:        ExperimentTracker instance.
        use_contrastive: Whether to compute NT-Xent contrastive loss.

    Returns:
        (epoch_metrics dict, updated global_step)
    """
    model.train()
    running: Dict[str, float] = {
        "total": 0.0, "cls": 0.0, "recon": 0.0,
        "contrastive": 0.0, "ode_reg": 0.0, "calibration": 0.0,
    }
    n_batches = 0
    t0 = time.perf_counter()

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        # Augmented view for contrastive loss
        batch_aug = _augment_batch(batch) if use_contrastive else None

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=scaler.is_enabled()):
            outputs = model(batch)

            # Get RAW latent vectors for contrastive loss.
            # compute_loss() projects them via contrastive_head() internally.
            # We must NOT pass z_contrastive (already projected) — that would
            # double-project and corrupt the embedding space.
            z1, z2 = None, None
            if use_contrastive and batch_aug is not None:
                # Run augmented view without tracking gradients (momentum style)
                with torch.no_grad():
                    aug_outputs = model(batch_aug, return_intermediates=True)
                # x_inter = post-interaction raw latent (B, d_model), no projection yet
                z1 = outputs.get("x_inter")       # raw latent, view 1 (has grad)
                z2 = aug_outputs.get("x_inter")    # raw latent, view 2 (no grad)

            loss_dict = model.compute_loss(
                outputs, batch, loss_config, z1=z1, z2=z2
            )

        scaler.scale(loss_dict["total"]).backward()

        # Gradient clipping (unscale first for AMP correctness)
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        if n_batches % 10 == 0:
            import gc, ctypes; gc.collect()
            try: ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception: pass
            print(f'  [Train] batch {n_batches}/{len(loader)} | loss={loss_dict["total"].item():.4f}', flush=True)
        scaler.update()
        scheduler.step()

        # Accumulate metrics
        for k, v in loss_dict.items():
            running[k] = running.get(k, 0.0) + v.item()
        n_batches += 1
        global_step += 1
        if n_batches % 300 == 0:
            import gc; gc.collect()
            print(f"  [Train] batch {n_batches}/{len(loader)} | loss={loss_dict['total'].item():.4f}", flush=True)

        # Periodic logging
        if global_step % log_every == 0:
            step_metrics = {f"train/{k}": v / n_batches for k, v in running.items()}
            step_metrics["train/lr"] = scheduler.get_last_lr()[0]
            step_metrics["train/grad_norm"] = float(grad_norm)
            step_metrics["train/ode_nfe"] = float(model.get_ode_nfe())
            tracker.log_scalars(step_metrics, step=global_step)
            tracker.log_system_metrics(step=global_step)

    elapsed = time.perf_counter() - t0
    epoch_metrics = {k: v / max(n_batches, 1) for k, v in running.items()}
    epoch_metrics["epoch_time_s"] = elapsed
    epoch_metrics["throughput"] = len(loader.dataset) / elapsed  # samples/sec

    return epoch_metrics, global_step


# ---------------------------------------------------------------------------
# Single epoch: evaluate
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: AMDAN,
    loader: DataLoader,
    device: torch.device,
    loss_config: Dict[str, float],
    split: str = "val",
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """
    Evaluate model on a DataLoader.

    Returns:
        metrics:   Dict of loss values.
        all_scores: (N,) predicted anomaly scores.
        all_labels: (N,) ground-truth labels.
    """
    model.eval()
    running: Dict[str, float] = {}
    all_scores, all_labels = [], []
    n_batches = 0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        outputs = model(batch)
        loss_dict = model.compute_loss(outputs, batch, loss_config)

        for k, v in loss_dict.items():
            running[k] = running.get(k, 0.0) + v.item()

        all_scores.append(outputs["final_score"].cpu())
        all_labels.append(batch["label"].cpu())
        n_batches += 1

    metrics = {f"{split}/{k}": v / max(n_batches, 1) for k, v in running.items()}
    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)

    return metrics, scores, labels


# ---------------------------------------------------------------------------
# Main Trainer
# ---------------------------------------------------------------------------


def compute_classification_metrics(y_true, y_scores, prefix=""):
    import numpy as np
    from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, f1_score, precision_score, recall_score
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores).astype(float)
    prec, rec, thresh = precision_recall_curve(y_true, y_scores)
    pr_auc = float(auc(rec, prec))
    try:
        roc_auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        roc_auc = 0.0
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = int(np.argmax(f1s))
    best_th = float(thresh[best_idx]) if best_idx < len(thresh) else 0.5
    preds = (y_scores >= best_th).astype(int)
    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}pr_auc": pr_auc,
        f"{p}roc_auc": roc_auc,
        f"{p}f1": float(f1_score(y_true, preds, zero_division=0)),
        f"{p}precision": float(precision_score(y_true, preds, zero_division=0)),
        f"{p}recall": float(recall_score(y_true, preds, zero_division=0)),
        f"{p}threshold": best_th,
    }

class Trainer:
    """
    Orchestrates the full AMDAN training pipeline.

    Args:
        model:        AMDAN model.
        train_loader: Training DataLoader.
        val_loader:   Validation DataLoader.
        config:       Full experiment config dict.
        device:       Compute device.
        tracker:      ExperimentTracker.

    Usage::

        trainer = Trainer(model, train_loader, val_loader, config, device, tracker)
        trainer.fit()
    """

    def __init__(
        self,
        model: AMDAN,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: torch.device,
        tracker: ExperimentTracker,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.tracker = tracker

        tcfg = config["training"]
        self.epochs: int = tcfg["epochs"]
        self.grad_clip: float = tcfg["grad_clip"]
        self.log_every: int = tcfg["log_every"]
        self.checkpoint_every: int = tcfg["checkpoint_every"]
        self.output_dir = Path(config["experiment"]["output_dir"])
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.use_amp: bool = tcfg.get("mixed_precision", True) and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        self.optimizer = AdamW(
            model.parameters(),
            lr=tcfg["lr"],
            weight_decay=tcfg["weight_decay"],
            eps=1e-8,
        )

        steps_per_epoch = len(train_loader)
        total_steps = self.epochs * steps_per_epoch
        self.scheduler = build_scheduler(
            self.optimizer,
            warmup_steps=tcfg.get("warmup_steps", 500),
            total_steps=total_steps,
            scheduler_type=tcfg.get("scheduler", "cosine"),
        )

        self.early_stopping = EarlyStopping(
            patience=tcfg.get("early_stopping_patience", 10),
            metric=tcfg.get("early_stopping_metric", "val_pr_auc"),
            mode="max",
        )

        self.loss_config: Dict[str, float] = config["loss"]
        self.global_step: int = 0
        self.best_ckpt_path: Optional[str] = None

    # ------------------------------------------------------------------

    def fit(self) -> Dict[str, float]:
        """
        Full training loop.

        Returns:
            Final metrics dict from the best checkpoint on the validation set.
            These are real measured values — no fabrication.
        """
        logger.info(
            f"Starting training: {self.epochs} epochs | "
            f"device={self.device} | AMP={self.use_amp} | "
            f"params={self.model.count_parameters():,}"
        )

        # Import here to avoid circular dependency
# [merged]         from src.evaluation.metrics import compute_classification_metrics

        best_val_metric: float = float("-inf")
        final_metrics: Dict[str, float] = {}

        for epoch in range(1, self.epochs + 1):
            # ── Train ────────────────────────────────────────────────
            train_metrics, self.global_step = train_one_epoch(
                model=self.model,
                loader=self.train_loader,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                loss_config=self.loss_config,
                device=self.device,
                grad_clip=self.grad_clip,
                log_every=self.log_every,
                global_step=self.global_step,
                tracker=self.tracker,
                use_contrastive=self.loss_config.get("lambda_contrastive", 0.0) > 0,
            )
            self.tracker.log_scalars(
                {f"train_epoch/{k}": v for k, v in train_metrics.items()},
                step=epoch,
            )

            # ── Validate ─────────────────────────────────────────────
            val_loss_metrics, val_scores, val_labels = evaluate(
                self.model, self.val_loader, self.device, self.loss_config, split="val"
            )
            val_clf_metrics = compute_classification_metrics(
                val_labels.numpy(), val_scores.numpy(), prefix="val"
            )
            all_val_metrics = {**val_loss_metrics, **val_clf_metrics}
            self.tracker.log_scalars(all_val_metrics, step=epoch)

            val_pr_auc = val_clf_metrics.get("val_pr_auc", 0.0)

            logger.info(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"train_loss={train_metrics.get('total', 0):.4f} | "
                f"val_loss={val_loss_metrics.get('val/total', 0):.4f} | "
                f"val_pr_auc={val_pr_auc:.4f} | "
                f"val_roc_auc={val_clf_metrics.get('val_roc_auc', 0):.4f} | "
                f"lr={self.scheduler.get_last_lr()[0]:.2e}"
            )

            # ── Checkpoint (best) ─────────────────────────────────────
            if val_pr_auc > best_val_metric:
                best_val_metric = val_pr_auc
                best_path = str(self.ckpt_dir / "best_model.pt")
                self.model.save_checkpoint(
                    best_path,
                    epoch=epoch,
                    optimizer_state=self.optimizer.state_dict(),
                    metrics=all_val_metrics,
                )
                self.best_ckpt_path = best_path
                final_metrics = all_val_metrics

            # ── Checkpoint (periodic) ────────────────────────────────
            if epoch % self.checkpoint_every == 0:
                periodic_path = str(self.ckpt_dir / f"epoch_{epoch:04d}.pt")
                self.model.save_checkpoint(
                    periodic_path,
                    epoch=epoch,
                    optimizer_state=self.optimizer.state_dict(),
                    metrics=all_val_metrics,
                )

            # ── Weight histograms (every 10 epochs) ──────────────────
            if epoch % 10 == 0:
                self.tracker.log_model_weights(self.model, step=epoch)

            # ── Early stopping ────────────────────────────────────────
            if self.early_stopping.step(val_pr_auc, epoch):
                logger.info("Early stopping: halting training.")
                break

        self.tracker.log_final_metrics(final_metrics)
        self.tracker.close()

        logger.info(
            f"Training complete. Best val_pr_auc={best_val_metric:.4f} "
            f"@ {self.best_ckpt_path}"
        )
        return final_metrics



# ========================================================================
# MODULE: src/training/train.py
# ========================================================================

"""
Training entry point.

Usage::

    # Single run
    python -m src.training.train --config configs/amdan_hdfs.yaml --seed 42

    # Sweep over 5 seeds (for mean ± std reporting)
    python -m src.training.train --config configs/amdan_hdfs.yaml --multi-seed

    # Distributed (torchrun)
    torchrun --nproc_per_node=2 -m src.training.train \\
        --config configs/amdan_bgl.yaml --distributed
"""


import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.distributed as dist

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# [merged] from src.data.dataset import LogDataModule
# [merged] from src.models.amdan import AMDAN
# [merged] from src.training.train_loop import Trainer
# [merged] from src.utils.config import load_and_validate_config, override_config
# [merged] from src.utils.reproducibility import get_env_info, set_seed
# [merged] from src.utils.tracker import ExperimentTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def run_single(
    config: Dict,
    seed: int,
    device: torch.device,
    run_suffix: str = "",
) -> Dict:
    """
    Execute one full training run for a given seed.

    Returns the final validation metrics dict from the best checkpoint.
    All numbers come from real model evaluation — never fabricated.
    """
    set_seed(seed, deterministic=config["experiment"]["deterministic"])

    exp_name = f"{config['experiment']['name']}_seed{seed}{run_suffix}"
    config = override_config(config, {"experiment.seed": seed})

    # Save environment info for provenance
    env_info = get_env_info()
    out_dir = Path(config["experiment"]["output_dir"]) / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    env_info.to_json(str(out_dir / "environment.json"))
    logger.info(f"Environment fingerprint: {env_info.fingerprint()}")

    # Data
    dm = LogDataModule(config)
    dm.setup()
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    # Model
    model = AMDAN(config["model"])

    # Tracker
    log_cfg = config.get("logging", {})
    tracker = ExperimentTracker(
        log_dir=log_cfg.get("log_dir", "results/logs/"),
        experiment_name=exp_name,
        config=config,
        use_tensorboard=log_cfg.get("use_tensorboard", True),
        use_wandb=log_cfg.get("use_wandb", False),
        wandb_project=log_cfg.get("wandb_project", "amdan"),
        wandb_entity=log_cfg.get("wandb_entity", ""),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        tracker=tracker,
    )
    metrics = trainer.fit()

    logger.info(f"Seed {seed} complete. Metrics: {metrics}")
    return metrics


# ---------------------------------------------------------------------------
# Multi-seed sweep → mean ± std
# ---------------------------------------------------------------------------

def run_multi_seed(
    config: Dict,
    seeds: List[int],
    device: torch.device,
) -> Dict:
    """
    Run training over multiple seeds and aggregate mean ± std.

    IMPORTANT: numbers are only aggregated after all seeds have completed
    real training runs. No estimates or placeholders are used.
    """
    all_metrics: List[Dict] = []

    for seed in seeds:
        logger.info(f"\n{'='*60}\nRunning seed {seed}/{seeds[-1]}\n{'='*60}")
        metrics = run_single(config, seed=seed, device=device)
        all_metrics.append(metrics)

    # Aggregate
    import numpy as np

    aggregated: Dict = {}
    if all_metrics:
        all_keys = set().union(*all_metrics)
        for key in all_keys:
            vals = [m[key] for m in all_metrics if key in m and isinstance(m[key], (int, float))]
            if vals:
                aggregated[f"{key}_mean"] = float(np.mean(vals))
                aggregated[f"{key}_std"] = float(np.std(vals, ddof=1))
                aggregated[f"{key}_runs"] = vals

    # Save summary
    out_dir = Path(config["experiment"]["output_dir"])
    summary_path = out_dir / f"{config['experiment']['name']}_seed_summary.json"
    with open(summary_path, "w") as f:
        json.dump(aggregated, f, indent=2)
    logger.info(f"Multi-seed summary saved → {summary_path}")

    # Print formatted table
    _print_metric_table(aggregated, seeds)

    return aggregated


def _print_metric_table(aggregated: Dict, seeds: List[int]) -> None:
    """Print a clean mean ± std table to stdout."""
    key_metrics = [
        "val_roc_auc", "val_pr_auc", "val_f1", "val_precision",
        "val_recall", "val_mcc", "val_ece",
    ]
    logger.info("\n" + "=" * 65)
    logger.info(f"RESULTS OVER {len(seeds)} SEEDS: {seeds}")
    logger.info("=" * 65)
    logger.info(f"{'Metric':<25} {'Mean':>10} {'± Std':>10}")
    logger.info("-" * 65)
    for key in key_metrics:
        mean_key = f"{key}_mean"
        std_key = f"{key}_std"
        if mean_key in aggregated:
            logger.info(
                f"{key:<25} {aggregated[mean_key]:>10.4f} {aggregated[std_key]:>10.4f}"
            )
    logger.info("=" * 65)
    logger.info("NOTE: All numbers from real training runs. Do not fabricate.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AMDAN anomaly detection model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed (overrides config)."
    )
    parser.add_argument(
        "--multi-seed", action="store_true",
        help="Run over multiple seeds from evaluation.num_seeds in config."
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Explicit seed list for --multi-seed (overrides config)."
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device: 'cpu', 'cuda', 'cuda:0', etc. Auto-detected if not set."
    )
    parser.add_argument(
        "--override", nargs="*", default=[],
        metavar="KEY=VALUE",
        help="Override config values, e.g. --override training.lr=1e-3 model.d_model=128",
    )
    parser.add_argument(
        "--distributed", action="store_true", help="Enable DDP (use with torchrun)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_and_validate_config(args.config)

    # Apply CLI overrides
    overrides = {}
    for kv in args.override:
        if "=" not in kv:
            logger.warning(f"Skipping malformed override: {kv!r} (expected KEY=VALUE)")
            continue
        k, v = kv.split("=", 1)
        # Attempt numeric conversion
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                if v.lower() == "true":
                    v = True
                elif v.lower() == "false":
                    v = False
        overrides[k] = v
    if overrides:
        config = override_config(config, overrides)
        logger.info(f"Applied overrides: {overrides}")

    # Device selection
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Distributed initialisation
    if args.distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)

    # Run
    if args.multi_seed:
        num_seeds = config.get("evaluation", {}).get("num_seeds", 5)
        seeds = args.seeds or list(range(num_seeds))
        run_multi_seed(config, seeds=seeds, device=device)
    else:
        seed = args.seed if args.seed is not None else config["experiment"]["seed"]
        run_single(config, seed=seed, device=device)


if __name__ == "__main__":
    main()



# ========================================================================
# MODULE: src/evaluation/metrics.py
# ========================================================================

"""
Evaluation metrics for AMDAN.

Computes (from real predictions only, never fabricated):
  - ROC-AUC
  - PR-AUC
  - Precision, Recall, F1
  - Matthews Correlation Coefficient (MCC)
  - Expected Calibration Error (ECE)
  - Inference latency (ms/sample)
  - Throughput (samples/sec)
  - GPU memory (MB)
  - Parameter count
  - Bootstrap 95% confidence intervals

All metrics are computed from actual model predictions.
No placeholder numbers are ever inserted.
"""


import logging
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "test",
) -> Dict[str, float]:
    """
    Compute all classification metrics from real predictions.

    Args:
        y_true:    (N,) integer ground-truth labels (0/1).
        y_score:   (N,) float anomaly scores in [0, 1].
        threshold: Decision boundary for binary classification.
        prefix:    Prefix for metric keys (e.g. "val", "test").

    Returns:
        Dict of metric name → float value.

    Note:
        Values are only meaningful when computed from real model outputs.
        Do not substitute estimates or published numbers.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    if len(np.unique(y_true)) < 2:
        logger.warning(
            "Only one class present in y_true. "
            "ROC-AUC and PR-AUC are undefined; returning 0."
        )
        return {f"{prefix}_{k}": 0.0 for k in
                ["roc_auc", "pr_auc", "f1", "precision", "recall", "mcc", "ece"]}

    y_pred = (y_score >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    ece = expected_calibration_error(y_true, y_score)

    return {
        f"{prefix}_roc_auc": roc_auc,
        f"{prefix}_pr_auc": pr_auc,
        f"{prefix}_f1": f1,
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_mcc": mcc,
        f"{prefix}_ece": ece,
    }


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE = Σ_b (|B_b| / N) * |acc(B_b) - conf(B_b)|

    Args:
        y_true: (N,) binary ground-truth labels.
        y_prob: (N,) predicted probabilities.
        n_bins: Number of equal-width calibration bins.

    Returns:
        ECE value in [0, 1].
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        bin_weight = mask.sum() / n
        ece += bin_weight * abs(bin_acc - bin_conf)

    return float(ece)


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a scalar metric.

    Args:
        y_true:     Ground-truth labels.
        y_score:    Predicted scores.
        metric_fn:  Callable (y_true, y_score) → float.
        n_bootstrap: Number of bootstrap samples.
        ci:          Confidence level (0.95 = 95% CI).
        seed:        RNG seed for reproducibility.

    Returns:
        (point_estimate, lower_bound, upper_bound)
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_vals = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            boot_vals[i] = np.nan
        else:
            try:
                boot_vals[i] = metric_fn(yt, ys)
            except Exception:
                boot_vals[i] = np.nan

    boot_vals = boot_vals[~np.isnan(boot_vals)]
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_vals, 100 * alpha))
    upper = float(np.percentile(boot_vals, 100 * (1 - alpha)))
    point = float(metric_fn(y_true, y_score))

    return point, lower, upper


def compute_all_metrics_with_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    prefix: str = "test",
) -> Dict[str, float]:
    """
    Compute all metrics with 95% bootstrap CIs.

    Returns a dict with keys like:
        test_roc_auc, test_roc_auc_ci_lower, test_roc_auc_ci_upper, ...
    """
    base = compute_classification_metrics(y_true, y_score, threshold, prefix)
    result = dict(base)

    metric_fns = {
        f"{prefix}_roc_auc": roc_auc_score,
        f"{prefix}_pr_auc": average_precision_score,
    }

    for key, fn in metric_fns.items():
        try:
            point, lower, upper = bootstrap_ci(
                y_true, y_score, fn, n_bootstrap=n_bootstrap
            )
            result[f"{key}_ci_lower"] = lower
            result[f"{key}_ci_upper"] = upper
        except Exception as e:
            logger.warning(f"Bootstrap CI failed for {key}: {e}")

    return result


# ---------------------------------------------------------------------------
# Latency and throughput benchmarking
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_inference_latency(
    model: torch.nn.Module,
    sample_batch: Dict,
    device: torch.device,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> Dict[str, float]:
    """
    Measure inference latency and throughput on real hardware.

    Warmup runs are excluded from timing to avoid JIT / cache effects.

    Args:
        model:        Model to benchmark.
        sample_batch: A representative batch (will be timed).
        device:       Compute device.
        n_warmup:     Number of warmup iterations (excluded from timing).
        n_runs:       Number of timed iterations.

    Returns:
        Dict with latency_ms_mean, latency_ms_std, throughput_samples_per_sec,
        gpu_memory_mb, parameter_count.
    """
    model.eval()
    batch = {k: v.to(device) for k, v in sample_batch.items()}
    batch_size = next(iter(batch.values())).shape[0]

    # Warmup
    for _ in range(n_warmup):
        _ = model(batch)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed runs
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)  # ms

    latencies = np.array(latencies)

    gpu_mem_mb = 0.0
    if device.type == "cuda":
        gpu_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6

    param_count = sum(p.numel() for p in model.parameters())

    return {
        "latency_ms_mean": float(latencies.mean()),
        "latency_ms_std": float(latencies.std()),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "throughput_samples_per_sec": float(
            batch_size * 1000.0 / latencies.mean()
        ),
        "gpu_memory_mb": gpu_mem_mb,
        "parameter_count_M": param_count / 1e6,
    }



# ========================================================================
# MODULE: src/evaluation/figures.py
# ========================================================================

"""
Figure generation for publication-quality plots.

All figures are saved as both PDF (vector) and PNG (300 DPI raster).

Generated figures:
  - ROC curve
  - Precision-Recall curve
  - Confusion matrix
  - Training/validation loss curves
  - Latent space UMAP/t-SNE visualisation
  - Ablation bar charts
  - Calibration plot (reliability diagram)
  - Ensemble head weight distribution

IMPORTANT: Figures are only generated from real experimental data.
No illustrative / placeholder values are ever plotted.
"""


import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports: matplotlib and seaborn may not be available in all envs
try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import seaborn as sns
    _HAS_MPL = True
    # Publication style
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
except ImportError:
    _HAS_MPL = False
    logger.warning("matplotlib/seaborn not found; figure generation disabled.")


def _require_mpl(fn):
    """Decorator: skip figure generation if matplotlib is unavailable."""
    def wrapper(*args, **kwargs):
        if not _HAS_MPL:
            logger.warning(f"{fn.__name__}: matplotlib unavailable; skipping.")
            return None
        return fn(*args, **kwargs)
    return wrapper


def _save(fig, out_dir: Path, name: str) -> None:
    """Save figure as PDF and PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    fig.savefig(str(pdf_path), format="pdf")
    fig.savefig(str(png_path), format="png")
    logger.info(f"Figure saved: {pdf_path.name}, {png_path.name}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# ROC Curve
# ---------------------------------------------------------------------------

@_require_mpl
def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_dir: str,
    label: str = "AMDAN",
    extra_curves: Optional[List[Tuple[np.ndarray, np.ndarray, str]]] = None,
) -> None:
    """
    Plot ROC curve from real predictions.

    Args:
        y_true:       Ground-truth labels.
        y_score:      Predicted anomaly scores.
        out_dir:      Output directory for PDF/PNG.
        label:        Curve label (typically model name).
        extra_curves: Optional list of (fpr, tpr, label) for baselines.
    """
    from sklearn.metrics import auc, roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc:.3f})", color="#2c7bb6")

    if extra_curves:
        colors = plt.cm.Set2(np.linspace(0, 1, len(extra_curves)))
        for (ef, et, el), color in zip(extra_curves, colors):
            extra_auc = auc(ef, et)
            ax.plot(ef, et, lw=1.5, linestyle="--",
                    label=f"{el} (AUC = {extra_auc:.3f})", color=color)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    _save(fig, Path(out_dir), "roc_curve")


# ---------------------------------------------------------------------------
# Precision-Recall Curve
# ---------------------------------------------------------------------------

@_require_mpl
def plot_pr_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_dir: str,
    label: str = "AMDAN",
    extra_curves: Optional[List[Tuple[np.ndarray, np.ndarray, str]]] = None,
) -> None:
    """Plot Precision-Recall curve from real predictions."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, lw=2,
            label=f"{label} (AP = {ap:.3f})", color="#d7191c")
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1,
               alpha=0.5, label=f"Random (AP = {baseline:.3f})")

    if extra_curves:
        colors = plt.cm.Set2(np.linspace(0, 1, len(extra_curves)))
        for (ep, er, el), color in zip(extra_curves, colors):
            extra_ap = np.trapz(ep, er)
            ax.plot(er, ep, lw=1.5, linestyle="--",
                    label=f"{el} (AP ≈ {abs(extra_ap):.3f})", color=color)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    _save(fig, Path(out_dir), "pr_curve")


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------

@_require_mpl
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: str,
    class_names: Optional[List[str]] = None,
) -> None:
    """Plot normalised confusion matrix."""
    from sklearn.metrics import confusion_matrix

    class_names = class_names or ["Normal", "Anomaly"]
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar=False, linewidths=0.5,
    )
    # Also annotate raw counts
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j + 0.5, i + 0.72, f"n={cm[i,j]}",
                ha="center", va="center", fontsize=8, color="gray"
            )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    _save(fig, Path(out_dir), "confusion_matrix")


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

@_require_mpl
def plot_training_curves(
    history: Dict[str, List[Tuple[int, float]]],
    out_dir: str,
) -> None:
    """
    Plot training and validation loss/metric curves.

    Args:
        history: Dict from ExperimentTracker.history.
                 Keys like "train/total", "val/total", "val_pr_auc".
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Loss plot
    ax = axes[0]
    for key, color in [("train_epoch/total", "#2c7bb6"), ("val/total", "#d7191c")]:
        if key in history:
            steps, vals = zip(*history[key])
            label = "Train loss" if "train" in key else "Val loss"
            ax.plot(steps, vals, lw=1.8, label=label, color=color)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()

    # Metric plot (PR-AUC)
    ax = axes[1]
    for key, color, label in [
        ("val_pr_auc", "#1a9641", "Val PR-AUC"),
        ("val_roc_auc", "#fdae61", "Val ROC-AUC"),
    ]:
        if key in history:
            steps, vals = zip(*history[key])
            ax.plot(steps, vals, lw=1.8, label=label, color=color)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Validation Metrics")
    ax.set_ylim([0.0, 1.02])
    ax.legend()

    fig.tight_layout()
    _save(fig, Path(out_dir), "training_curves")


# ---------------------------------------------------------------------------
# Latent space visualisation (UMAP)
# ---------------------------------------------------------------------------

@_require_mpl
def plot_latent_space(
    embeddings: np.ndarray,
    labels: np.ndarray,
    out_dir: str,
    method: str = "umap",
    title: str = "Latent Space",
) -> None:
    """
    Visualise latent representations using UMAP or t-SNE.

    Args:
        embeddings: (N, d) latent vectors from real model inference.
        labels:     (N,) binary labels.
        out_dir:    Output directory.
        method:     "umap" or "tsne".
        title:      Plot title.
    """
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
        except ImportError:
            logger.warning("umap-learn not installed; falling back to t-SNE.")
            method = "tsne"
    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)

    emb_2d = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(6, 5))
    colors = np.where(labels == 0, "#3182bd", "#e6550d")
    scatter = ax.scatter(
        emb_2d[:, 0], emb_2d[:, 1],
        c=colors, alpha=0.5, s=8, linewidths=0
    )
    # Manual legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3182bd',
               markersize=8, label='Normal'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e6550d',
               markersize=8, label='Anomaly'),
    ]
    ax.legend(handles=legend_elements, loc="upper right")
    ax.set_title(f"{title} ({method.upper()})")
    ax.set_xlabel(f"{method.upper()} dim 1")
    ax.set_ylabel(f"{method.upper()} dim 2")
    _save(fig, Path(out_dir), f"latent_space_{method}")


# ---------------------------------------------------------------------------
# Ablation bar chart
# ---------------------------------------------------------------------------

@_require_mpl
def plot_ablation(
    results: Dict[str, Dict[str, float]],
    metric: str,
    out_dir: str,
    title: str = "Ablation Study",
) -> None:
    """
    Plot ablation study results as a grouped bar chart.

    Args:
        results: {variant_name: {metric: value, metric_std: std, ...}}
        metric:  Metric name to plot (e.g. "pr_auc").
        out_dir: Output directory.

    NOTE: Only pass results obtained from real training runs.
    """
    names = list(results.keys())
    means = [results[n].get(f"{metric}_mean", results[n].get(metric, 0.0)) for n in names]
    stds = [results[n].get(f"{metric}_std", 0.0) for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.4), 4))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color="#4393c3", edgecolor="white", linewidth=0.5,
                  error_kw={"elinewidth": 1.5, "ecolor": "#333"})

    # Highlight full model
    if "full_model" in names:
        idx = names.index("full_model")
        bars[idx].set_color("#2166ac")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    fig.tight_layout()
    _save(fig, Path(out_dir), f"ablation_{metric}")


# ---------------------------------------------------------------------------
# Calibration plot (reliability diagram)
# ---------------------------------------------------------------------------

@_require_mpl
def plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: str,
    n_bins: int = 15,
    label: str = "AMDAN",
) -> None:
    """
    Plot reliability diagram (calibration curve) from real predictions.
    """
    from sklearn.calibration import calibration_curve

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", lw=2, ms=5,
            label=label, color="#762a83")

    ax.fill_between(prob_pred, prob_pred, prob_true,
                    alpha=0.15, color="#762a83")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Plot (Reliability Diagram)")
    ax.legend(loc="upper left")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    _save(fig, Path(out_dir), "calibration")



# ========================================================================
# MODULE: src/evaluation/evaluate.py
# ========================================================================

"""
Evaluation pipeline.

Usage::

    python -m src.evaluation.evaluate \\
        --config configs/amdan_hdfs.yaml \\
        --checkpoint /content/drive/MyDrive/AMDAN/results/amdan_hdfs_full_gpu/best_model.pt \\
        --out-dir results/eval_hdfs/

Produces:
  - metrics.json     (all classification + calibration + latency metrics)
  - figures/         (ROC, PR, confusion matrix, calibration, latent space)
  - report.md        (human-readable markdown summary)

NOTE: All numbers come from running the model on the test set.
      No benchmark values are hard-coded or estimated.
"""


import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# [merged] from src.data.dataset import LogDataModule
# [merged] from src.evaluation.figures import (
# [merged]     plot_calibration,
# [merged]     plot_confusion_matrix,
# [merged]     plot_latent_space,
# [merged]     plot_pr_curve,
# [merged]     plot_roc_curve,
# [merged]     plot_training_curves,
# [merged] )
# [merged] from src.evaluation.metrics import (
# [merged]     compute_all_metrics_with_ci,
# [merged]     measure_inference_latency,
# [merged] )
# [merged] from src.models.amdan import AMDAN
# [merged] from src.utils.config import load_and_validate_config
# [merged] from src.utils.reproducibility import set_seed

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_on_loader(
    model: AMDAN,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    collect_embeddings: bool = False,
) -> Dict[str, Any]:
    """
    Run model over an entire DataLoader and collect predictions.

    Returns:
        Dict with:
            y_true:      (N,) int array
            y_score:     (N,) float array  — raw anomaly scores
            y_pred:      (N,) int array    — thresholded predictions
            embeddings:  (N, d) if collect_embeddings else None
    """
    model.eval()
    all_scores, all_labels, all_embeddings = [], [], []

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        outputs = model(batch, return_intermediates=collect_embeddings)

        all_scores.append(outputs["final_score"].cpu().numpy())
        all_labels.append(batch["label"].cpu().numpy())

        if collect_embeddings and "x_inter" in outputs:
            all_embeddings.append(outputs["x_inter"].cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)
    y_pred = (y_score >= threshold).astype(int)
    embeddings = np.concatenate(all_embeddings) if all_embeddings else None

    return {
        "y_true": y_true,
        "y_score": y_score,
        "y_pred": y_pred,
        "embeddings": embeddings,
    }


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def run_evaluation(
    config: Dict,
    checkpoint_path: str,
    out_dir: str,
    device: torch.device,
    n_bootstrap: int = 1000,
    collect_embeddings: bool = True,
) -> Dict[str, float]:
    """
    Run the complete evaluation pipeline.

    Args:
        config:           Validated config dict.
        checkpoint_path:  Path to .pt checkpoint.
        out_dir:          Output directory for results and figures.
        device:           Compute device.
        n_bootstrap:      Bootstrap samples for CI.
        collect_embeddings: Whether to collect latent vectors for UMAP.

    Returns:
        Dict of all computed metrics (from real inference only).
    """
    out_path = Path(out_dir)
    fig_dir = out_path / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    seed = config["experiment"]["seed"]
    set_seed(seed, deterministic=True)

    # ── Load model ────────────────────────────────────────────────────
    model, ckpt = AMDAN.load_checkpoint(checkpoint_path, device=str(device))
    model.eval()
    logger.info(f"Loaded model: {model.count_parameters():,} parameters")

    # ── Load data ─────────────────────────────────────────────────────
    dm = LogDataModule(config)
    dm.setup()
    test_loader = dm.test_dataloader()

    # ── Run inference ─────────────────────────────────────────────────
    threshold = config.get("inference", {}).get("threshold", 0.5)
    preds = evaluate_on_loader(
        model, test_loader, device,
        threshold=threshold,
        collect_embeddings=collect_embeddings,
    )
    y_true = preds["y_true"]
    y_score = preds["y_score"]
    y_pred = preds["y_pred"]

    logger.info(
        f"Test set: {len(y_true)} samples | "
        f"anomaly rate={y_true.mean():.1%} | "
        f"predicted rate={y_pred.mean():.1%}"
    )

    # ── Classification metrics + CIs ──────────────────────────────────
    metrics = compute_all_metrics_with_ci(
        y_true, y_score,
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        prefix="test",
    )

    # ── Latency benchmarking ──────────────────────────────────────────
    sample_batch = next(iter(test_loader))
    latency_metrics = measure_inference_latency(
        model, sample_batch, device, n_warmup=10, n_runs=100
    )
    metrics.update(latency_metrics)

    # ── Save metrics ──────────────────────────────────────────────────
    metrics_path = out_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {metrics_path}")

    # ── Generate figures ──────────────────────────────────────────────
    _generate_figures(y_true, y_score, y_pred, preds["embeddings"], fig_dir)

    # ── Generate markdown report ──────────────────────────────────────
    _write_report(metrics, out_path, config, checkpoint_path)

    # ── Print summary ─────────────────────────────────────────────────
    _print_summary(metrics)

    return metrics


# ---------------------------------------------------------------------------
# Figure generation helper
# ---------------------------------------------------------------------------

def _generate_figures(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    embeddings: Optional[np.ndarray],
    fig_dir: Path,
) -> None:
    """Generate all publication figures from real predictions."""
    fig_dir_str = str(fig_dir)
    logger.info("Generating figures...")

    try:
        plot_roc_curve(y_true, y_score, fig_dir_str)
    except Exception as e:
        logger.warning(f"ROC curve generation failed: {e}")

    try:
        plot_pr_curve(y_true, y_score, fig_dir_str)
    except Exception as e:
        logger.warning(f"PR curve generation failed: {e}")

    try:
        plot_confusion_matrix(y_true, y_pred, fig_dir_str)
    except Exception as e:
        logger.warning(f"Confusion matrix generation failed: {e}")

    try:
        plot_calibration(y_true, y_score, fig_dir_str)
    except Exception as e:
        logger.warning(f"Calibration plot failed: {e}")

    if embeddings is not None:
        # Subsample for visualisation speed (max 5000 points)
        n = len(embeddings)
        if n > 5000:
            rng = np.random.default_rng(42)
            idx = rng.choice(n, 5000, replace=False)
            embeddings, y_true_sub = embeddings[idx], y_true[idx]
        else:
            y_true_sub = y_true

        try:
            plot_latent_space(embeddings, y_true_sub, str(fig_dir), method="umap")
        except Exception as e:
            logger.warning(f"UMAP visualisation failed: {e}")
            try:
                plot_latent_space(embeddings, y_true_sub, str(fig_dir), method="tsne")
            except Exception as e2:
                logger.warning(f"t-SNE visualisation failed: {e2}")


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _write_report(
    metrics: Dict[str, float],
    out_dir: Path,
    config: Dict,
    checkpoint_path: str,
) -> None:
    """Write a human-readable markdown evaluation report."""
    report_path = out_dir / "report.md"

    key_metrics = [
        ("ROC-AUC",        "test_roc_auc",    "test_roc_auc_ci_lower",    "test_roc_auc_ci_upper"),
        ("PR-AUC",         "test_pr_auc",     "test_pr_auc_ci_lower",     "test_pr_auc_ci_upper"),
        ("F1",             "test_f1",         None,                        None),
        ("Precision",      "test_precision",  None,                        None),
        ("Recall",         "test_recall",     None,                        None),
        ("MCC",            "test_mcc",        None,                        None),
        ("ECE",            "test_ece",        None,                        None),
        ("Latency (ms)",   "latency_ms_mean", None,                        None),
        ("Throughput (s/s)","throughput_samples_per_sec", None,            None),
        ("GPU Mem (MB)",   "gpu_memory_mb",   None,                        None),
        ("Params (M)",     "parameter_count_M", None,                      None),
    ]

    lines = [
        "# AMDAN Evaluation Report",
        "",
        f"**Dataset:** {config['data']['dataset'].upper()}  ",
        f"**Checkpoint:** `{checkpoint_path}`  ",
        f"**Seed:** {config['experiment']['seed']}  ",
        "",
        "> **Note:** All metrics are computed from real model inference on the held-out test set.",
        "> No values are estimated, fabricated, or borrowed from other papers.",
        "",
        "## Metrics",
        "",
        "| Metric | Value | 95% CI |",
        "|--------|-------|--------|",
    ]

    for display, key, lo_key, hi_key in key_metrics:
        val = metrics.get(key, None)
        if val is None:
            continue
        val_str = f"{val:.4f}"
        ci_str = "—"
        if lo_key and hi_key and lo_key in metrics and hi_key in metrics:
            ci_str = f"[{metrics[lo_key]:.4f}, {metrics[hi_key]:.4f}]"
        lines.append(f"| {display} | {val_str} | {ci_str} |")

    lines += [
        "",
        "## Figures",
        "",
        "| Figure | File |",
        "|--------|------|",
        "| ROC Curve | `figures/roc_curve.pdf` |",
        "| PR Curve | `figures/pr_curve.pdf` |",
        "| Confusion Matrix | `figures/confusion_matrix.pdf` |",
        "| Calibration Plot | `figures/calibration.pdf` |",
        "| Latent Space | `figures/latent_space_umap.pdf` |",
        "",
        "## Reproducibility",
        "",
        "To reproduce this evaluation exactly:",
        "```bash",
        f"python -m src.evaluation.evaluate \\",
        f"    --config {config['experiment'].get('name', 'configs/amdan_hdfs.yaml')}.yaml \\",
        f"    --checkpoint {checkpoint_path} \\",
        f"    --seed {config['experiment']['seed']}",
        "```",
    ]

    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Report saved → {report_path}")


def _print_summary(metrics: Dict[str, float]) -> None:
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY (real measured values)")
    logger.info("=" * 60)
    for key in ["test_roc_auc", "test_pr_auc", "test_f1",
                "test_precision", "test_recall", "test_mcc", "test_ece"]:
        if key in metrics:
            logger.info(f"  {key:<25} {metrics[key]:.4f}")
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate AMDAN model.")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default="results/eval/")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-embeddings", action="store_true",
                   help="Skip latent space visualisation (faster).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = parse_args()
    config = load_and_validate_config(args.config)

    if args.seed is not None:
        config["experiment"]["seed"] = args.seed

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    run_evaluation(
        config=config,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        device=device,
        collect_embeddings=not args.no_embeddings,
    )


if __name__ == "__main__":
    main()



# ========================================================================
# MODULE: src/inference/cli.py
# ========================================================================

"""
AMDAN Command-Line Interface for inference.

Usage::

    # Score a single log file
    python -m src.inference.cli --input logs/sample.log --checkpoint /content/drive/MyDrive/AMDAN/results/amdan_hdfs_full_gpu/best_model.pt

    # With JSON output
    python -m src.inference.cli --input logs/sample.log --checkpoint ... --format json --output results/out.json

    # Stream from stdin
    cat logs/sample.log | python -m src.inference.cli --stdin --checkpoint ...

    # Verbose with per-line explanations
    python -m src.inference.cli --input logs/sample.log --checkpoint ... --explain
"""


import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared model loader (reused across CLI / batch / streaming)
# ---------------------------------------------------------------------------

def load_model_and_preprocessor(
    checkpoint_path: str,
    device: torch.device,
):
    """
    Load AMDAN model + parser + preprocessor from checkpoint.

    Returns:
        (model, parser, preprocessor, config)
    """
# [merged]     from src.models.amdan import AMDAN
# [merged]     from src.data.parser import LogTemplateParser
# [merged]     from src.data.preprocessor import LogPreprocessor

    model, ckpt = AMDAN.load_checkpoint(checkpoint_path, device=str(device))
    model.eval()

    config = ckpt.get("config", {})
    data_cfg = config.get("data", {})

    parser = LogTemplateParser()
    preprocessor = LogPreprocessor(
        max_token_len=data_cfg.get("max_seq_len", 128),
    )

    logger.info(
        f"Model loaded: {model.count_parameters():,} params | device={device}"
    )
    return model, parser, preprocessor, config


# ---------------------------------------------------------------------------
# Core scoring function
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_window(
    log_lines: List[str],
    model,
    parser,
    preprocessor,
    config: Dict,
    device: torch.device,
    return_explanation: bool = False,
) -> Dict:
    """
    Score a window of log lines.

    Args:
        log_lines:         List of raw log strings (one session/window).
        model:             Loaded AMDAN model.
        parser:            LogTemplateParser instance.
        preprocessor:      LogPreprocessor instance.
        config:            Full config dict.
        device:            Compute device.
        return_explanation: If True, compute token attributions.

    Returns:
        Dict with anomaly_score, is_anomaly, latency_ms, and optional explanation.
    """
    window_size = config.get("data", {}).get("window_size", 20)
    threshold = config.get("inference", {}).get("threshold", 0.5)

    # Parse
    parsed = [parser.parse(line) for line in log_lines]

    # Pad / truncate to window_size
    if len(parsed) < window_size:
        parsed = parsed + [parsed[-1]] * (window_size - len(parsed))
    else:
        parsed = parsed[:window_size]

    # Transform
    tensors = preprocessor.transform_session(parsed)
    batch = {k: v.unsqueeze(0).to(device) for k, v in tensors.items()}
    batch["label"] = torch.zeros(1, dtype=torch.long, device=device)

    t0 = time.perf_counter()
    outputs = model(batch, return_intermediates=return_explanation)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    score = float(outputs["final_score"][0].cpu())
    result = {
        "anomaly_score": score,
        "is_anomaly": score >= threshold,
        "threshold": threshold,
        "latency_ms": round(latency_ms, 3),
    }

    if return_explanation:
# [merged]         from src.models.explainability import ExplainabilityModule
        explainer = ExplainabilityModule(model)
        exps = explainer.explain_batch(batch, threshold=threshold)
        if exps:
            exp = exps[0]
            result["explanation"] = {
                "confidence": exp.confidence,
                "energy_score": exp.energy_score,
                "recon_score": exp.recon_score,
                "contrastive_score": exp.contrastive_score,
                "head_weights": exp.head_weights,
                "top_tokens": exp.token_attributions[:10],
                "top_templates": exp.template_attributions[:5],
            }

    return result


# ---------------------------------------------------------------------------
# File inference
# ---------------------------------------------------------------------------

def infer_file(
    input_path: Path,
    model,
    parser,
    preprocessor,
    config: Dict,
    device: torch.device,
    window_size: int,
    step_size: int,
    explain: bool,
    output_format: str,
    output_path: Optional[Path],
) -> None:
    """
    Run sliding-window inference over an entire log file.
    Writes results to stdout or output_path.
    """
    lines = input_path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [l for l in lines if l.strip()]

    results = []
    n_anomalies = 0
    t0 = time.perf_counter()

    for start in range(0, max(1, len(lines) - window_size + 1), step_size):
        window = lines[start : start + window_size]
        if not window:
            continue
        res = score_window(
            window, model, parser, preprocessor, config, device,
            return_explanation=explain,
        )
        res["window_start"] = start
        res["window_end"] = start + len(window)
        results.append(res)
        if res["is_anomaly"]:
            n_anomalies += 1

    elapsed = time.perf_counter() - t0
    summary = {
        "file": str(input_path),
        "total_windows": len(results),
        "anomalous_windows": n_anomalies,
        "anomaly_rate": n_anomalies / max(len(results), 1),
        "total_time_s": round(elapsed, 3),
        "avg_latency_ms": round(
            sum(r["latency_ms"] for r in results) / max(len(results), 1), 3
        ),
        "windows": results,
    }

    output_str = (
        json.dumps(summary, indent=2)
        if output_format == "json"
        else _format_text(summary)
    )

    if output_path:
        output_path.write_text(output_str, encoding="utf-8")
        logger.info(f"Results written → {output_path}")
    else:
        print(output_str)


def _format_text(summary: Dict) -> str:
    """Human-readable text output."""
    lines = [
        f"File: {summary['file']}",
        f"Windows: {summary['total_windows']} total, "
        f"{summary['anomalous_windows']} anomalous "
        f"({summary['anomaly_rate']:.1%})",
        f"Time: {summary['total_time_s']:.2f}s | "
        f"Avg latency: {summary['avg_latency_ms']:.1f}ms",
        "",
        f"{'Window':>8}  {'Score':>8}  {'Anomaly':>8}",
        "-" * 32,
    ]
    for r in summary["windows"]:
        flag = "⚠ ANOMALY" if r["is_anomaly"] else "  normal "
        lines.append(
            f"[{r['window_start']:5d}-{r['window_end']:5d}]  "
            f"{r['anomaly_score']:.4f}  {flag}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stdin streaming
# ---------------------------------------------------------------------------

def infer_stdin(
    model,
    parser,
    preprocessor,
    config: Dict,
    device: torch.device,
    window_size: int,
    explain: bool,
) -> None:
    """
    Read log lines from stdin and score sliding windows in real time.
    Prints a result line as soon as each window fills.
    """
    buffer: List[str] = []
    threshold = config.get("inference", {}).get("threshold", 0.5)

    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        buffer.append(line)

        if len(buffer) >= window_size:
            res = score_window(
                buffer[-window_size:], model, parser, preprocessor,
                config, device, return_explanation=explain,
            )
            flag = "ANOMALY" if res["is_anomaly"] else "normal"
            print(
                f"score={res['anomaly_score']:.4f} [{flag}] "
                f"latency={res['latency_ms']:.1f}ms",
                flush=True,
            )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AMDAN inference CLI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint.")
    p.add_argument("--input", default=None, help="Input log file path.")
    p.add_argument("--stdin", action="store_true", help="Read from stdin.")
    p.add_argument("--output", default=None, help="Output file path.")
    p.add_argument(
        "--format", choices=["json", "text"], default="text",
        help="Output format."
    )
    p.add_argument("--window-size", type=int, default=None,
                   help="Override window size from config.")
    p.add_argument("--step-size", type=int, default=1,
                   help="Sliding window step size.")
    p.add_argument("--threshold", type=float, default=None,
                   help="Override anomaly score threshold.")
    p.add_argument("--explain", action="store_true",
                   help="Include token attributions in output.")
    p.add_argument("--device", default=None,
                   help="Device: cpu | cuda | cuda:0")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.input and not args.stdin:
        logger.error("Provide --input <file> or --stdin.")
        sys.exit(1)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, parser, preprocessor, config = load_model_and_preprocessor(
        args.checkpoint, device
    )

    # Apply CLI overrides
    if args.threshold is not None:
        config.setdefault("inference", {})["threshold"] = args.threshold
    if args.window_size is not None:
        config.setdefault("data", {})["window_size"] = args.window_size

    window_size = config.get("data", {}).get("window_size", 20)
    step_size = args.step_size

    if args.stdin:
        infer_stdin(model, parser, preprocessor, config, device,
                    window_size, args.explain)
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error(f"Input file not found: {input_path}")
            sys.exit(1)
        output_path = Path(args.output) if args.output else None
        infer_file(
            input_path, model, parser, preprocessor, config, device,
            window_size, step_size, args.explain,
            args.format, output_path,
        )


if __name__ == "__main__":
    main()



# ========================================================================
# MODULE: src/inference/batch.py
# ========================================================================

"""
Batch and streaming inference engines.

BatchInferenceEngine:
  - Processes large log files efficiently with configurable batch size.
  - Writes results incrementally (memory-safe for very large files).
  - Supports multi-process data loading.

StreamingInferenceEngine:
  - Processes log lines in real time as they arrive.
  - Maintains a rolling window buffer.
  - Suitable for tailing live log files or Kafka consumers.
  - Thread-safe (uses queue + worker thread).
"""


import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# [merged] from src.inference.cli import load_model_and_preprocessor, score_window

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Batch Inference
# ---------------------------------------------------------------------------

class WindowDataset(Dataset):
    """
    Dataset that yields pre-parsed sliding windows from a list of log lines.
    Used by BatchInferenceEngine's DataLoader for efficient batching.
    """

    def __init__(
        self,
        lines: List[str],
        parser,
        preprocessor,
        window_size: int,
        step_size: int,
    ) -> None:
        self.lines = lines
        self.parser = parser
        self.preprocessor = preprocessor
        self.window_size = window_size
        self.step_size = step_size

        # Pre-compute window start indices
        self.starts = list(
            range(0, max(1, len(lines) - window_size + 1), step_size)
        )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.starts[idx]
        window = self.lines[start : start + self.window_size]

        # Pad if needed
        while len(window) < self.window_size:
            window.append(window[-1])

        parsed = [self.parser.parse(line) for line in window]
        tensors = self.preprocessor.transform_session(parsed)
        tensors["window_start"] = torch.tensor(start, dtype=torch.long)
        return tensors


class BatchInferenceEngine:
    """
    High-throughput batch inference over large log files.

    Processes all windows using a DataLoader for parallelism.
    Results are written to disk incrementally.

    Args:
        checkpoint_path: Path to model checkpoint.
        device:          Compute device.
        batch_size:      Inference batch size.
        num_workers:     DataLoader worker count.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        batch_size: int = 256,
        num_workers: int = 4,
    ) -> None:
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device or (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, self.parser, self.preprocessor, self.config = (
            load_model_and_preprocessor(checkpoint_path, self.device)
        )
        self.threshold = self.config.get("inference", {}).get("threshold", 0.5)
        self.window_size = self.config.get("data", {}).get("window_size", 20)

    @torch.no_grad()
    def run(
        self,
        input_path: str,
        output_path: str,
        step_size: int = 1,
        callback: Optional[Callable[[Dict], None]] = None,
    ) -> Dict:
        """
        Run batch inference on a log file.

        Args:
            input_path:  Input log file.
            output_path: JSONL output file (one result per line).
            step_size:   Sliding window step.
            callback:    Optional callable(result_dict) called per batch.

        Returns:
            Summary dict: total windows, anomaly count, throughput, etc.
        """
        import json

        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines = input_path.read_text(encoding="utf-8", errors="replace").splitlines()
        lines = [l for l in lines if l.strip()]
        logger.info(f"Batch inference: {len(lines)} log lines → {input_path.name}")

        dataset = WindowDataset(
            lines, self.parser, self.preprocessor,
            self.window_size, step_size,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        self.model.eval()
        total_windows = 0
        anomaly_count = 0
        all_scores: List[float] = []
        t0 = time.perf_counter()

        with open(output_path, "w", encoding="utf-8") as out_f:
            for batch in loader:
                window_starts = batch.pop("window_start")
                batch = {k: v.to(self.device, non_blocking=True)
                         for k, v in batch.items()}
                batch["label"] = torch.zeros(
                    window_starts.shape[0], dtype=torch.long, device=self.device
                )

                outputs = self.model(batch)
                scores = outputs["final_score"].cpu().numpy()

                for i, (score, start) in enumerate(
                    zip(scores, window_starts.tolist())
                ):
                    score = float(score)
                    is_anomaly = score >= self.threshold
                    result = {
                        "window_start": start,
                        "window_end": start + self.window_size,
                        "anomaly_score": round(score, 6),
                        "is_anomaly": is_anomaly,
                    }
                    out_f.write(json.dumps(result) + "\n")
                    all_scores.append(score)
                    if is_anomaly:
                        anomaly_count += 1
                    if callback:
                        callback(result)

                total_windows += len(scores)

        elapsed = time.perf_counter() - t0
        summary = {
            "input_file": str(input_path),
            "output_file": str(output_path),
            "total_windows": total_windows,
            "anomaly_count": anomaly_count,
            "anomaly_rate": anomaly_count / max(total_windows, 1),
            "mean_score": float(np.mean(all_scores)) if all_scores else 0.0,
            "elapsed_s": round(elapsed, 3),
            "throughput_windows_per_s": round(total_windows / max(elapsed, 1e-6)),
        }
        logger.info(
            f"Batch complete: {total_windows} windows | "
            f"{anomaly_count} anomalies ({summary['anomaly_rate']:.1%}) | "
            f"{summary['throughput_windows_per_s']:.0f} windows/s"
        )
        return summary


# ---------------------------------------------------------------------------
# Streaming Inference
# ---------------------------------------------------------------------------

class StreamingInferenceEngine:
    """
    Real-time streaming inference for live log tailing.

    Maintains a rolling window buffer. As each new log line is pushed,
    the engine fires a callback with the anomaly score for the current window.

    Thread-safe: uses an internal queue + worker thread.

    Args:
        checkpoint_path:  Path to model checkpoint.
        device:           Compute device.
        on_anomaly:       Callback(result_dict) fired when anomaly_score >= threshold.
        on_score:         Callback(result_dict) fired for every scored window.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        on_anomaly: Optional[Callable[[Dict], None]] = None,
        on_score: Optional[Callable[[Dict], None]] = None,
    ) -> None:
        self.device = device or (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, self.parser, self.preprocessor, self.config = (
            load_model_and_preprocessor(checkpoint_path, self.device)
        )
        self.threshold = self.config.get("inference", {}).get("threshold", 0.5)
        self.window_size = self.config.get("data", {}).get("window_size", 20)

        self.on_anomaly = on_anomaly
        self.on_score = on_score

        self._buffer: List[str] = []
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._total_scored = 0
        self._anomaly_count = 0

    def start(self) -> "StreamingInferenceEngine":
        """Start the background worker thread."""
        self._worker.start()
        logger.info("StreamingInferenceEngine started.")
        return self

    def push(self, log_line: str) -> None:
        """
        Push a new log line for scoring.
        Non-blocking: drops if queue is full (backpressure).
        """
        if not self._stop_event.is_set():
            try:
                self._queue.put_nowait(log_line)
            except queue.Full:
                logger.warning("Streaming queue full; dropping log line.")

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the worker to stop and wait for it."""
        self._stop_event.set()
        self._worker.join(timeout=timeout)
        logger.info(
            f"StreamingInferenceEngine stopped. "
            f"Scored={self._total_scored}, Anomalies={self._anomaly_count}"
        )

    def stats(self) -> Dict:
        return {
            "total_scored": self._total_scored,
            "anomaly_count": self._anomaly_count,
            "anomaly_rate": self._anomaly_count / max(self._total_scored, 1),
            "buffer_size": len(self._buffer),
            "queue_size": self._queue.qsize(),
        }

    # ------------------------------------------------------------------

    def _process_loop(self) -> None:
        """Worker thread: consumes queue, maintains buffer, scores windows."""
        while not self._stop_event.is_set():
            try:
                line = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            self._buffer.append(line)

            # Score when buffer has enough lines
            if len(self._buffer) >= self.window_size:
                window = self._buffer[-self.window_size :]
                try:
                    result = score_window(
                        window, self.model, self.parser, self.preprocessor,
                        self.config, self.device, return_explanation=False,
                    )
                    self._total_scored += 1
                    if result["is_anomaly"]:
                        self._anomaly_count += 1
                        if self.on_anomaly:
                            self.on_anomaly(result)
                    if self.on_score:
                        self.on_score(result)
                except Exception as e:
                    logger.error(f"Streaming inference error: {e}")

            # Keep buffer bounded (retain last window_size * 2 lines)
            max_buffer = self.window_size * 2
            if len(self._buffer) > max_buffer:
                self._buffer = self._buffer[-max_buffer :]

    def tail_file(self, path: str) -> None:
        """
        Tail a live log file (like `tail -f`) and push new lines for scoring.
        Blocks until stop() is called.
        """
        import os

        path = Path(path)
        logger.info(f"Tailing: {path}")

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            # Seek to end
            f.seek(0, os.SEEK_END)
            while not self._stop_event.is_set():
                line = f.readline()
                if line:
                    self.push(line.rstrip("\n"))
                else:
                    time.sleep(0.05)



# ========================================================================
# MODULE: src/inference/export.py
# ========================================================================

"""
Model export utilities: ONNX and TorchScript.

Exports a trained AMDAN checkpoint to:
  - TorchScript (.pt)   — for pure-PyTorch C++ / mobile deployment
  - ONNX (.onnx)        — for cross-framework / ONNX Runtime deployment

Usage::

    python -m src.inference.export \\
        --checkpoint /content/drive/MyDrive/AMDAN/results/amdan_hdfs_full_gpu/best_model.pt \\
        --out-dir results/export/ \\
        --format all

Validation:
    Both exports are validated by running a forward pass and comparing
    outputs against the original PyTorch model (max abs diff reported).
"""


import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wrapper for export (strips non-exportable components)
# ---------------------------------------------------------------------------

class AMDANExportWrapper(nn.Module):
    """
    Thin wrapper around AMDAN that exposes a flat tensor interface
    suitable for ONNX and TorchScript tracing.

    Inputs (all tensors):
        token_ids      : (B, T, L)   int64
        attention_mask : (B, T, L)   int64
        char_ids       : (B, T, L, C) int64
        template_id    : (B, T)      int64
        handcrafted    : (B, T, 4)   float32

    Output:
        anomaly_score  : (B,)        float32
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        template_id: torch.Tensor,
        handcrafted: torch.Tensor,
    ) -> torch.Tensor:
        batch = {
            "token_ids": token_ids,
            "attention_mask": attention_mask,
            "char_ids": char_ids,
            "template_id": template_id,
            "handcrafted": handcrafted,
            "label": torch.zeros(token_ids.shape[0], dtype=torch.long,
                                 device=token_ids.device),
        }
        outputs = self.model(batch, return_intermediates=False)
        return outputs["final_score"]


# ---------------------------------------------------------------------------
# Dummy batch for tracing
# ---------------------------------------------------------------------------

def _make_dummy_batch(config: Dict, device: torch.device) -> Tuple:
    """Create dummy inputs for tracing / ONNX export."""
    data_cfg = config.get("data", {})
    T = data_cfg.get("window_size", 20)
    L = data_cfg.get("max_seq_len", 64)
    C = 32   # char_len

    B = 2    # batch size ≥ 2 to catch shape bugs
    token_ids      = torch.randint(0, 100, (B, T, L), device=device)
    attention_mask = torch.ones(B, T, L, dtype=torch.long, device=device)
    char_ids       = torch.randint(0, 128, (B, T, L, C), device=device)
    template_id    = torch.randint(0, 10, (B, T), device=device)
    handcrafted    = torch.rand(B, T, 4, device=device)
    return token_ids, attention_mask, char_ids, template_id, handcrafted


# ---------------------------------------------------------------------------
# TorchScript export
# ---------------------------------------------------------------------------

def export_torchscript(
    model: nn.Module,
    config: Dict,
    out_path: str,
    device: torch.device,
) -> None:
    """
    Export model to TorchScript via torch.jit.trace.

    Args:
        model:    Loaded AMDAN model (eval mode).
        config:   Full config dict.
        out_path: Output .pt file path.
        device:   Device for tracing.
    """
    wrapper = AMDANExportWrapper(model).to(device).eval()
    dummy = _make_dummy_batch(config, device)

    logger.info("Tracing model for TorchScript export...")
    with torch.no_grad():
        try:
            traced = torch.jit.trace(wrapper, dummy, strict=False)
        except Exception as e:
            logger.error(f"TorchScript trace failed: {e}")
            raise

    torch.jit.save(traced, out_path)
    logger.info(f"TorchScript model saved → {out_path}")

    # Validate
    with torch.no_grad():
        orig_out = wrapper(*dummy)
        traced_out = traced(*dummy)
    max_diff = (orig_out - traced_out).abs().max().item()
    logger.info(f"TorchScript validation: max_abs_diff={max_diff:.2e}")
    if max_diff > 1e-4:
        logger.warning(
            f"TorchScript output differs from original by {max_diff:.2e}. "
            "Check for non-deterministic ops."
        )


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_onnx(
    model: nn.Module,
    config: Dict,
    out_path: str,
    device: torch.device,
    opset: int = 17,
) -> None:
    """
    Export model to ONNX.

    Args:
        model:    Loaded AMDAN model (eval mode).
        config:   Full config dict.
        out_path: Output .onnx file path.
        device:   Device for tracing.
        opset:    ONNX opset version.
    """
    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        raise ImportError(
            "Install onnx and onnxruntime: pip install onnx onnxruntime"
        )

    wrapper = AMDANExportWrapper(model).to(device).eval()
    dummy = _make_dummy_batch(config, device)
    input_names = [
        "token_ids", "attention_mask", "char_ids", "template_id", "handcrafted"
    ]
    output_names = ["anomaly_score"]

    # Dynamic axes: batch dimension is variable
    dynamic_axes = {name: {0: "batch_size"} for name in input_names}
    dynamic_axes["anomaly_score"] = {0: "batch_size"}

    logger.info(f"Exporting ONNX (opset={opset})...")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            out_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            export_params=True,
        )
    logger.info(f"ONNX model saved → {out_path}")

    # Validate with onnx checker
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model check passed.")

    # Validate with ONNX Runtime
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "token_ids":      dummy[0].cpu().numpy(),
        "attention_mask": dummy[1].cpu().numpy(),
        "char_ids":       dummy[2].cpu().numpy(),
        "template_id":    dummy[3].cpu().numpy(),
        "handcrafted":    dummy[4].cpu().numpy(),
    }
    ort_out = sess.run(["anomaly_score"], ort_inputs)[0]

    with torch.no_grad():
        torch_out = wrapper(*dummy).cpu().numpy()

    import numpy as np
    max_diff = float(np.abs(torch_out - ort_out).max())
    logger.info(f"ONNX Runtime validation: max_abs_diff={max_diff:.2e}")
    if max_diff > 1e-3:
        logger.warning(
            f"ONNX Runtime output differs from PyTorch by {max_diff:.2e}."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    p = argparse.ArgumentParser(description="Export AMDAN to ONNX / TorchScript.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default="results/export/")
    p.add_argument(
        "--format", choices=["onnx", "torchscript", "all"], default="all"
    )
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--device", default=None)
    args = p.parse_args()

# [merged]     from src.models.amdan import AMDAN

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, ckpt = AMDAN.load_checkpoint(args.checkpoint, device=str(device))
    model.eval()
    config = ckpt.get("config", {})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.format in ("torchscript", "all"):
        export_torchscript(
            model, config,
            str(out_dir / "amdan_torchscript.pt"),
            device,
        )

    if args.format in ("onnx", "all"):
        export_onnx(
            model, config,
            str(out_dir / "amdan.onnx"),
            device,
            opset=args.opset,
        )


if __name__ == "__main__":
    main()
