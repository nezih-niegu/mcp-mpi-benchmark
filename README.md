# mcp-mpi-benchmark

Is MPI a useful high-performance middleware for MCP-like agent/tool
communication?

This repository answers that with two complementary experiments: an end-to-end
comparison of two complete systems, and a transport microbenchmark that
isolates the middleware itself. The distinction matters more than any number
either experiment produces, so it is stated up front in
[Interpretation caveats](#interpretation-caveats).

Managed entirely with [uv](https://docs.astral.sh/uv/). There is no
`requirements.txt`, no `python -m venv`, and nothing to activate — `uv run`
synchronizes the environment on every invocation.

---

## Installation

Requires [uv](https://docs.astral.sh/uv/). Targets **macOS and Linux**; see
[Platform](#platform).

**Try it without installing anything:**

```bash
uvx --from git+https://github.com/YOUR-USER/mcp-mpi-benchmark mcp-mpi-benchmark --help
```

**Install as a tool:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install git+https://github.com/YOUR-USER/mcp-mpi-benchmark
```

If the command `mcp-mpi-benchmark` is not found afterwards, run
`uv tool update-shell` and open a new terminal.

**Develop locally:**

```bash
git clone https://github.com/YOUR-USER/mcp-mpi-benchmark
cd mcp-mpi-benchmark
uv sync --all-groups
uv run mcp-mpi-benchmark --help
```

> Replace `YOUR-USER` with the real repository owner. That URL is a
> placeholder, not a published package.

### The MPI runtime

`mpi4py` needs `libmpi` plus an `mpiexec` launcher. This project declares the
`mpich` PyPI wheel as a dependency, so `uv sync` gives you a **self-contained
environment** — its own `mpiexec` and `libmpi`, no system package and no root:

```bash
uv run which mpiexec        # -> .venv/bin/mpiexec
uv run python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

On a cluster you will usually want the site MPI instead, for the correct
interconnect and scheduler integration. Then: `uv remove mpich`, load the site
module, and point the CLI at its launcher with `MPIEXEC=/path/to/mpiexec`.

### Platform

macOS and Linux. The project has **not** been hardened for Windows: MPI
launchers, process-launch semantics and the shared-memory transport all differ
there, and `mpi4py` on Windows needs MS-MPI rather than the wheel used here. If
you need Windows, WSL2 is the realistic path.

---

## Commands

Every command is a subcommand of one CLI:

```bash
uv run mcp-mpi-benchmark --help
uv run mcpbench --help                # short alias, same program
```

| Command | What it does |
|---|---|
| `check` | Verify NVIDIA MCP, Ollama, the model, MPI and the tool backend. Runs no benchmark. |
| `mcp` | Experiment A, MCP arm. `--local` runs it against a loopback MCP server. |
| `mpi` | Experiment A, MPI half: coordinator + Ollama agent + CUDA tool worker. |
| `transport` | Experiment B: transport microbenchmark, MPI vs local HTTP/JSON-RPC. |
| `selftest` | Exercise the three-rank message flow with no Ollama needed. |
| `analyze` | Statistics, CSV summaries, publication figures. |
| `benchmark` | The complete experiment: B, then A, then analysis. |

### One script for all three arms

```bash
chmod +x run_benchmark.sh       # if your transfer dropped the exec bit
./run_benchmark.sh              # every arm the machine can run
./run_benchmark.sh --quick      # 1 warm-up, 3 repetitions
./run_benchmark.sh --only local_mcp,mpi_ollama
./run_benchmark.sh --help
```

(`bash run_benchmark.sh` works too, if the file arrived non-executable.)

It probes dependencies first, skips arms whose services are missing (naming
them, never faking them), runs the rest, and prints a status table. An arm
failing never stops the others.

**Three arms, and the reason there are three:**

| Arm | What it is | Needs |
|---|---|---|
| `local_mcp` | Real MCP protocol over loopback, serving the same CUDA corpus as the MPI tool worker | nothing |
| `nvidia_mcp` | The hosted NVIDIA CUDA MCP endpoint | network + credentials |
| `mpi_ollama` | The MPI pipeline with a local model | Ollama + a pulled model |

`local_mcp` exists because comparing hosted MCP against MPI confounds
*protocol* with *network location*: an internet round trip is tens of
milliseconds, shared memory is microseconds. Whatever that comparison shows is
mostly geography. So:

```text
local_mcp  vs  mpi_ollama   -> differs only in middleware   <- the real question
nvidia_mcp vs  local_mcp    -> differs only in distance
nvidia_mcp vs  mpi_ollama   -> differs in everything at once
```

`analyze` reports all three pairs with that caption attached.

### Individual commands

```bash
uv run mcp-mpi-benchmark check
uv run mcp-mpi-benchmark transport
uv run mcp-mpi-benchmark mcp --local
uv run mcp-mpi-benchmark selftest
uv run mcp-mpi-benchmark mcp  --warmup 2 --repetitions 10
uv run mcp-mpi-benchmark mpi  --warmup 2 --repetitions 10
uv run mcp-mpi-benchmark analyze
uv run mcp-mpi-benchmark benchmark
```

### You do not type `mpiexec`

`mpiexec -n 3 uv run ...` would start three independent uv processes that each
try to resolve and sync the environment, racing on the lock. So the MPI
commands detect that they are not already inside an MPI job and re-exec
themselves through `mpiexec` using the interpreter uv already selected:

```bash
uv run mcp-mpi-benchmark mpi --nranks 3      # launches mpiexec for you
```

To drive the launcher yourself — a scheduler, a multi-node host file, a
debugger — use `--no-launch`:

```bash
mpiexec -n 3 -hostfile hosts \
    uv run --no-sync mcp-mpi-benchmark mpi --no-launch
```

`--no-sync` matters there: it stops each rank re-resolving the environment.

Rank count is `--nranks/-n`, default 3 (the minimum).

### Where results go

Outputs land in `./results/` **relative to the directory you ran from**, not
inside the installed package. So an installed tool works from any scratch
directory:

```bash
mkdir -p ~/runs/2026-08-22 && cd ~/runs/2026-08-22
mcp-mpi-benchmark transport
mcp-mpi-benchmark analyze
```

### Configuration

Defaults ship inside the wheel (`mcp_mpi_benchmark/assets/`). Resolution order
for each data file: explicit `--config` path → a copy in the current working
directory → the packaged default. A checkout stays editable while an installed
tool still works with no files around it.

Precedence: **packaged defaults < `config/benchmark.yaml` < environment < CLI
flags**. Copy `.env.example` to `.env` for credentials; `.env` is gitignored
and secrets are never read from source or YAML.

```bash
cp .env.example .env
export OLLAMA_MODEL=qwen2.5:14b
export NVIDIA_CUDA_MCP_TOKEN=...        # or NVIDIA_API_KEY / NGC_API_KEY
```

To edit the config or prompt set, drop a copy where you run:

```bash
mkdir config
uv run python -c "import shutil; \
from mcp_mpi_benchmark.common.config import DEFAULT_CONFIG_PATH as p; \
shutil.copy(p, 'config/benchmark.yaml')"
```

### Ollama setup

```bash
ollama serve
ollama pull qwen2.5:14b
export OLLAMA_MODEL=qwen2.5:14b
```

The model is configurable and never hard-coded. The benchmark **will not
download a model for you**: if the configured model is absent it fails with the
exact `ollama pull` command to run. Preflight checks reachability, model
presence, and native tool-calling support; models without native support fall
back to a JSON-object protocol, and every record marks which path was used
(`native_tool_call`) so reliability is not overstated.

---

## Architecture

```text
 User Query
     |
     v
+-------------------+
| Rank 0            |   tool registry, routing, timing,
| Coordinator       |   failure recording, result persistence
| MCP-like Host     |
+---------+---------+
          |  user_prompt  (JSON over MPI, TAG_PROMPT=10)
          v
+-------------------+
| Rank 1            |   inference #1: is a tool needed,
| Ollama Agent      |   with which arguments?
+---------+---------+
          |  tool_call    (TAG_TOOL_CALL=11)
          v
+-------------------+
| Rank 0  Router    |   resolves tool name -> owning rank
+---------+---------+
          |  tool_call
          v
+-------------------+
| Rank 2            |   cuda_docs_search
| CUDA Tool Worker  |   backend: local corpus | nvidia_mcp proxy
+---------+---------+
          |  tool_result  (TAG_TOOL_RESULT=12)
          v
+-------------------+
| Rank 1            |   inference #2, streamed:
| Ollama Agent      |   T11 first token, T12 done
+---------+---------+
          |  final_answer (TAG_FINAL_RESPONSE=13)
          v
      Rank 0 -> results/raw_results.jsonl
```

Extra tool or agent ranks need no protocol change: rank 0 resolves a tool name
to a rank through its registry.

The MCP baseline speaks the real protocol — JSON-RPC 2.0 over Streamable HTTP:
`initialize`, `notifications/initialized`, `tools/list`, `tools/call`, with SSE
frame handling, session IDs and a legacy HTTP+SSE fallback. Not a REST call
wearing an MCP hat.

### Message envelope

```json
{
  "request_id": "uuid",
  "message_type": "tool_call",
  "source_rank": 1,
  "destination_rank": 2,
  "timestamp_ns": 0,
  "payload": {}
}
```

Types: `discover_tools`, `tool_manifest`, `user_prompt`, `tool_call`,
`tool_result`, `final_answer`, `error`, `shutdown` — each with its own MPI tag,
so a receiver discriminates without unpacking the payload.

Transport uses `Isend`/`Irecv` over `MPI.BYTE` with `Iprobe` + `Get_count` for
sizing. mpi4py's lowercase `send`/`recv` are deliberately avoided: they pickle
Python objects, which would hide the serialization cost being measured and
bypass the JSON boundary. No collective appears inside a timed request;
barriers separate benchmark phases only.

---

## Metrics

Instrumentation points, all `time.perf_counter_ns()`:

| Mark | Rank | Meaning |
|------|------|---------|
| T0 | 0 | user prompt accepted |
| T1 | 0 | serialization completed |
| T2 | 0 | message sent |
| T3 | 1 | agent receives message |
| T4 | 1 | tool call generated |
| T5 | 1 | tool request leaves agent |
| T6 | 2 | tool worker receives request |
| T7 | 2 | tool execution starts |
| T8 | 2 | tool execution ends |
| T9 | 2 | result leaves tool worker |
| T10 | 1 | agent receives result |
| T11 | 1 | first output token |
| T12 | 1 | generation finished |

Derived:

| Metric | Definition |
|--------|------------|
| `total_ms` | T12 − T0 |
| `tool_latency_ms` | T8 − T7 (rank 2 only) |
| `tool_roundtrip_ms` | T10 − T5 (rank 1 only) |
| `interconnect_ms` | `tool_roundtrip_ms` − `tool_latency_ms` |
| `serialization_ms` | summed `json.dumps`/`json.loads` across all hops |
| `communication_ms` | `interconnect_ms` − `serialization_ms` |
| `ttft_ms` | T11 − T0 |
| `post_tool_ttft_ms` | T11 − T10 |
| `tokens_per_second` | `generated_tokens / generation_seconds` |

Token counts come from Ollama's `eval_count` when available and are flagged
`token_counts_exact: true`. Otherwise a ~4-chars-per-token estimate is used and
the flag is `false`; the two are never mixed silently.

**Clock discipline.** `perf_counter_ns` has no shared epoch across processes.
`Timeline.delta_ms` refuses to subtract marks taken on different ranks unless
the run is declared single-node. Every cross-rank quantity that matters
(`tool_roundtrip_ms`, `interconnect_ms`) is a round trip measured from one
rank, so it stays valid on a cluster.

Reliability, per execution: `success`, `valid_tool_call`, `tool_call_attempts`,
`tool_errors`, `json_parse_errors`, `timeouts`, `final_answer_generated`.

```text
Task Success Rate      = successful_queries / total_queries
Tool Call Success Rate = valid_tool_calls / attempted_tool_calls
```

A local model can be faster while producing less reliable structured tool
calls, so latency without these rates is not a result.

Defaults: 2 warm-ups, 10 measured repetitions, seed 42. Warm-ups are recorded
with `"phase": "warmup"` and excluded from every statistic. Query order is
reshuffled per repetition from the seed, and the resolved configuration is
snapshotted to `results/run_config.json`.

## Output files

```text
results/
├── raw_results.jsonl        one line per execution, warm-ups labelled
├── transport_results.jsonl  one line per transport round trip
├── selftest_results.jsonl   plumbing diagnostics, system="mpi_selftest"
├── summary.csv              system,metric,n,mean,median,std,p50,p90,p95,p99,min,max,ci95
├── query_results.csv        one row per query execution
├── transport_summary.csv    per transport × payload size
├── analysis_report.txt      the printed analysis
├── run_config.json          resolved config, for reproduction
├── logs/rank{N}.log         structured per-rank event logs
└── figures/                 .png and .pdf
```

Raw observations are never discarded in favour of aggregates. Because latency
distributions are right-skewed, **read the median, p95 and p99 before the
mean**. Self-test records are tagged `mpi_selftest` and the analyser refuses to
treat them as benchmark data — there is a test asserting this.

---

## Interpretation caveats

### The end-to-end benchmark does not isolate MPI

Experiment A compares two systems that differ in at least three ways at once:

1. **Model execution** — a hosted NVIDIA service versus a local Ollama model.
2. **Network location** — an internet round trip versus shared memory on one
   machine. This dominates everything else and has nothing to do with MPI.
3. **External services** — an unknown remote stack with its own queuing,
   caching and rate limiting.

A speedup from Experiment A is a statement about *two deployments*, not about
MPI. If the MPI pipeline wins, the likely explanation is that the model is
nearby, not that the middleware is fast.

**Experiment B is the experiment that isolates middleware overhead.** Both
transports carry identical JSON payloads, both peers do identical work, and
every latency is a round trip measured on one rank. What is left is transport.

To narrow Experiment A as far as it can be narrowed, run the MPI pipeline with
`--tool-backend nvidia_mcp` and the baseline with `--generate`: both systems
then read the same documentation source and both end in generation by the same
local model.

### Oversubscription invalidates small-message MPI numbers

Running more ranks than cores does not degrade results gracefully — it changes
their shape. Measured on the reference host (1 vCPU, 3 ranks, MPICH 5.0.1):

| Payload | MPI p50 | HTTP p50 |
|--------:|--------:|---------:|
| 256 B | 6.93 ms | 0.13 ms |
| 512 B | 6.96 ms | 0.13 ms |
| 1 KiB | 7.14 ms | 0.13 ms |
| 2 KiB | 7.07 ms | 0.16 ms |
| 4 KiB | 6.80 ms | 0.14 ms |
| **8 KiB** | **0.06 ms** | 0.18 ms |

A 100× *improvement* from making the message bigger is not physics. The cliff
sits at MPICH's shared-memory eager boundary and is reproducible: it survives
reversing the payload order (so it is not a warm-up artifact) and is unaffected
by `MPIR_CVAR_POLLS_BEFORE_YIELD`. Below the eager threshold the sender
completes locally without waking the peer, so on a single-core host the peer
does not observe the message until the scheduler next runs it — roughly one CFS
quantum. Above the threshold the protocol requires peer participation and
forces an immediate handoff.

**Any sub-8 KiB MPI measurement taken on an oversubscribed node is
scheduler-bound and must be discarded.** The CLI warns when
`nranks > cpu_count` and stamps `oversubscribed` into every transport record.
MCP control messages are usually small, so this is precisely the regime the
question is about — which is why the hardware requirement is not optional.

### Other honest limits

- **Local corpus ≠ NVIDIA docs.** With `--tool-backend local`, rank 2 searches
  a corpus of originally authored reference material written for this
  benchmark, not a copy of NVIDIA's documentation. It exists so the pipeline is
  runnable offline and deterministic. Records are labelled
  `tool_backend: "local"`. Do not compare local-backend tool latency against
  hosted MCP tool latency and call it a transport result.
- **Missing dependencies are reported, never simulated.** If the endpoint is
  unreachable, credentials are absent, Ollama is down, the model is missing, or
  MPI is unavailable, the run aborts naming the failed dependency and writes
  nothing. `analyze` prints `NO DATA` and emits a header-only summary rather
  than inventing rows.
- **Ollama warm-up is real.** The first inference after model load is much
  slower. Two warm-ups is a floor; raise `--warmup` if p99 looks bimodal.
- **Single-tool workload.** Every query routes through one `cuda_docs_search`
  call. Multi-tool and parallel fan-out — where MPI collectives would plausibly
  matter — are not measured here.

---

## Development

```bash
uv sync --all-groups
uv run pytest              # unit + a real 3-rank MPI integration test
uv run ruff check .
uv build                   # sdist + wheel
```

Tests cover the JSON boundary, request ids, malformed messages, MPI tag
mapping, timing derivation and the cross-clock guard, statistics and
percentiles, timeout behaviour, the tool registry, config precedence and asset
fallback, the prompt-dataset contract, warm-up and self-test exclusion, and CSV
shape. The MCP client is exercised against a local stub server speaking the
real protocol, including SSE-framed `tools/call` and a 401 path. The MPI
integration test skips if no launcher is installed.

## Layout

```text
pyproject.toml                    dependencies, entry points, tool config
uv.lock                           committed; pins the exact environment
.python-version                   pinned interpreter
src/mcp_mpi_benchmark/
├── cli.py                        Typer CLI, mpiexec auto-launch
├── __main__.py                   `python -m mcp_mpi_benchmark`
├── analysis.py                   statistics, CSVs, figures
├── assets/                       packaged config, prompts, CUDA corpus
├── common/                       messages, serialization, metrics, config,
│                                 logging, Ollama client
├── mcp_baseline/                 MCP Streamable-HTTP client + runner
├── mpi_ollama/                   protocol, coordinator, agent, tool worker
└── transport_benchmark/          Experiment B
tests/
```
