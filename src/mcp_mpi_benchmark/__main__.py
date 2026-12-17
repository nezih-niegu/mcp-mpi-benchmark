"""Allows `python -m mcp_mpi_benchmark`.

Not redundant with the console script: this path works even when the uv tool
bin directory is not on PATH, and it is what the CLI uses when it re-execs
itself under mpiexec.
"""

from mcp_mpi_benchmark.cli import main

main()
