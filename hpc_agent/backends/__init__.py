"""HPC execution backends."""

from hpc_agent.backends.base import Backend, JobHandle, JobResult, JobSpec, JobState
from hpc_agent.backends.mock import MockBackend
from hpc_agent.backends.slurm_ssh import SlurmSSHBackend


def build_backend(name: str, config) -> Backend:
    if name == "mock":
        return MockBackend(seed=getattr(config, "seed", 0), noise_kind=getattr(config, "mock_noise", "legacy"))
    if name == "slurm_ssh":
        return SlurmSSHBackend(config.ssh, dry_run=config.guardrails.dry_run)
    raise ValueError(f"unknown backend: {name}")


__all__ = [
    "Backend",
    "JobHandle",
    "JobResult",
    "JobSpec",
    "JobState",
    "MockBackend",
    "SlurmSSHBackend",
    "build_backend",
]
