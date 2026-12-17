"""Benchmarking MPI as middleware for MCP-like agent/tool communication.

Kept intentionally light: importing this package must not pull in mpi4py or
matplotlib, so `--help` works before an MPI runtime is installed.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
