#!/usr/bin/env bash
#
# run_benchmark.sh - drive every arm of the MCP vs CUDA MCP vs MPI comparison.
#
#   ./run_benchmark.sh                 # everything the machine can run
#   ./run_benchmark.sh --quick         # 1 warm-up, 3 repetitions
#   ./run_benchmark.sh --only local_mcp,mpi_ollama
#   ./run_benchmark.sh --help
#
# Design rules this script follows, in order of importance:
#
#   1. A missing external service is REPORTED, never simulated. An arm that
#      cannot run is skipped and named in the summary. No arm invents numbers.
#   2. One arm failing never stops the others. Experiment B needs no network
#      and will produce results on a laptop with the wifi off.
#   3. Every arm reads the SAME prompt dataset, seed, warm-up and repetition
#      count, so the arms are comparable by construction.
#
set -uo pipefail

# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------
WARMUP=2
REPETITIONS=10
SEED=42
NRANKS=3
RESULTS_DIR="results"
ONLY=""
SKIP_TRANSPORT=0
GENERATE=0
FRESH=0

ARMS_ALL="transport local_mcp nvidia_mcp mpi_ollama"

usage() {
    # print the leading comment block, stopping at the first line of code
    awk 'NR == 1 { next }
         /^#/    { sub(/^# ?/, ""); print; next }
         { exit }' "$0"
    cat <<'EOF'

Options:
  --warmup N          warm-up executions per query      (default 2)
  --repetitions N     measured executions per query     (default 10)
  --seed N            deterministic query ordering      (default 42)
  --nranks N          MPI ranks                         (default 3)
  --results-dir DIR   output directory                  (default results)
  --only LIST         comma-separated subset of:
                        transport,local_mcp,nvidia_mcp,mpi_ollama
  --skip-transport    shorthand for dropping Experiment B
  --generate          make the MCP arms end in generation by the local model,
                      so their totals are comparable with mpi_ollama
  --quick             --warmup 1 --repetitions 3
  --fresh             delete the results directory first
  -h, --help          this message

Arms:
  transport    Experiment B. MPI vs local HTTP/JSON-RPC, identical payloads.
               The only experiment that isolates middleware overhead.
  local_mcp    Real MCP protocol over loopback, same CUDA corpus as the MPI
               tool worker. The control that separates protocol from distance.
  nvidia_mcp   Hosted NVIDIA CUDA MCP. Needs network + NVIDIA credentials.
  mpi_ollama   MPI pipeline with a local Ollama model. Needs Ollama + a model.

The comparison worth reading is local_mcp vs mpi_ollama: same host, same
corpus, same protocol work, differing only in middleware. nvidia_mcp vs
mpi_ollama compares two whole deployments and is dominated by network
location, not by MPI.
EOF
}

# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --warmup)        WARMUP="$2"; shift 2 ;;
        --repetitions)   REPETITIONS="$2"; shift 2 ;;
        --seed)          SEED="$2"; shift 2 ;;
        --nranks|-n)     NRANKS="$2"; shift 2 ;;
        --results-dir)   RESULTS_DIR="$2"; shift 2 ;;
        --only)          ONLY="$2"; shift 2 ;;
        --skip-transport) SKIP_TRANSPORT=1; shift ;;
        --generate)      GENERATE=1; shift ;;
        --quick)         WARMUP=1; REPETITIONS=3; shift ;;
        --fresh)         FRESH=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; echo "try --help" >&2; exit 2 ;;
    esac
done

# ---------------------------------------------------------------------------
# presentation
# ---------------------------------------------------------------------------
if [ -t 1 ]; then
    BOLD=$'\033[1m'; RED=$'\033[31m'; GREEN=$'\033[32m'
    YELLOW=$'\033[33m'; BLUE=$'\033[34m'; RESET=$'\033[0m'
else
    BOLD=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; RESET=""
fi

hr()   { printf '%s\n' "------------------------------------------------------------------------"; }
head1() { printf '\n%s%s%s\n' "$BOLD" "$*" "$RESET"; hr; }
ok()   { printf '%s  OK%s      %s\n' "$GREEN" "$RESET" "$*"; }
warn() { printf '%s  SKIP%s    %s\n' "$YELLOW" "$RESET" "$*"; }
fail() { printf '%s  FAILED%s  %s\n' "$RED" "$RESET" "$*"; }
info() { printf '%s  ..%s      %s\n' "$BLUE" "$RESET" "$*"; }

cd "$(dirname "$0")" || exit 1

# ---------------------------------------------------------------------------
# runner: prefer `uv run`, fall back to whatever python has the package
# ---------------------------------------------------------------------------
if command -v uv >/dev/null 2>&1 && [ -f pyproject.toml ]; then
    BENCH=(uv run --quiet mcp-mpi-benchmark)
    RUNNER="uv run"
elif command -v mcp-mpi-benchmark >/dev/null 2>&1; then
    BENCH=(mcp-mpi-benchmark)
    RUNNER="installed tool"
elif python3 -c "import mcp_mpi_benchmark" >/dev/null 2>&1; then
    BENCH=(python3 -m mcp_mpi_benchmark)
    RUNNER="python3 -m"
else
    echo "Cannot find the benchmark. Install uv (https://docs.astral.sh/uv/)" >&2
    echo "and run this from the repository root, or: uv tool install ." >&2
    exit 1
fi

selected() {
    [ -z "$ONLY" ] && return 0
    case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

STATUS_FILE="$(mktemp)"
trap 'rm -f "$STATUS_FILE"' EXIT
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >>"$STATUS_FILE"; }

# ---------------------------------------------------------------------------
# environment report
# ---------------------------------------------------------------------------
head1 "Environment"
CPUS=$( (command -v nproc >/dev/null && nproc) || sysctl -n hw.ncpu 2>/dev/null || echo 1 )
printf '  host          %s\n' "$(hostname 2>/dev/null || echo unknown)"
printf '  cpu cores     %s\n' "$CPUS"
printf '  runner        %s\n' "$RUNNER"
printf '  arms          %s\n' "${ONLY:-all}"
printf '  warmup/reps   %s / %s   seed %s\n' "$WARMUP" "$REPETITIONS" "$SEED"
printf '  mpi ranks     %s\n' "$NRANKS"
printf '  results       %s\n' "$RESULTS_DIR"

if [ "$NRANKS" -gt "$CPUS" ]; then
    printf '\n%sWARNING%s  %s MPI ranks on %s core(s).\n' "$YELLOW" "$RESET" "$NRANKS" "$CPUS"
    cat <<EOF
         Below MPICH's shared-memory eager threshold (~8 KiB) the sender
         completes locally without waking the peer, so on an oversubscribed
         host the peer does not see the message until the scheduler runs it.
         Small-message MPI latency then measures the scheduler, not the
         interconnect. Treat sub-8 KiB numbers from this run as invalid.
EOF
fi

if [ "$FRESH" -eq 1 ] && [ -d "$RESULTS_DIR" ]; then
    info "removing $RESULTS_DIR"
    rm -rf "${RESULTS_DIR:?}"
fi
mkdir -p "$RESULTS_DIR"

# Appending to an existing file silently doubles n and can mix configurations,
# which is the kind of error that survives all the way into a paper.
if [ -s "$RESULTS_DIR/raw_results.jsonl" ] && [ "$FRESH" -eq 0 ]; then
    printf '\n%sNOTE%s     %s/raw_results.jsonl already exists; this run APPENDS.\n' \
        "$YELLOW" "$RESET" "$RESULTS_DIR"
    printf '         Statistics will pool both runs. Use --fresh to start clean.\n'
fi

# ---------------------------------------------------------------------------
# dependency probe (advisory: it decides which arms to attempt)
# ---------------------------------------------------------------------------
head1 "Dependency check"
CHECK_JSON="$RESULTS_DIR/dependency_check.txt"
"${BENCH[@]}" check --nranks "$NRANKS" >"$CHECK_JSON" 2>&1
CHECK_RC=$?

probe() { grep -q "$1" "$CHECK_JSON" 2>/dev/null; }

HAVE_NVIDIA=0; HAVE_OLLAMA=0
if grep -A3 '"mcp_endpoint"' "$CHECK_JSON" | grep -q '"ok": true'; then HAVE_NVIDIA=1; fi
if grep -A3 '"ollama"'       "$CHECK_JSON" | grep -q '"ok": true'; then HAVE_OLLAMA=1; fi

[ "$HAVE_NVIDIA" -eq 1 ] && ok "NVIDIA CUDA MCP reachable" \
    || warn "NVIDIA CUDA MCP unavailable (see $CHECK_JSON)"
[ "$HAVE_OLLAMA" -eq 1 ] && ok "Ollama reachable with the configured model" \
    || warn "Ollama unavailable (see $CHECK_JSON)"
[ "$CHECK_RC" -eq 0 ] && ok "all dependencies present" \
    || info "some dependencies missing; affected arms will be skipped, not faked"

# ---------------------------------------------------------------------------
# Experiment B: transport microbenchmark
# ---------------------------------------------------------------------------
if selected transport && [ "$SKIP_TRANSPORT" -eq 0 ]; then
    head1 "Experiment B - transport microbenchmark (MPI vs local HTTP)"
    if "${BENCH[@]}" transport --nranks "$NRANKS" \
            --results "$RESULTS_DIR/transport_results.jsonl"; then
        record transport OK "MPI vs local HTTP, identical JSON payloads"
    else
        record transport FAILED "see output above"
    fi
else
    record transport SKIPPED "not selected"
fi

# ---------------------------------------------------------------------------
# Experiment A - arm 1: local MCP server on loopback
# ---------------------------------------------------------------------------
GEN_FLAG=()
[ "$GENERATE" -eq 1 ] && GEN_FLAG=(--generate)

if selected local_mcp; then
    head1 "Experiment A, arm 1 - local_mcp (real MCP protocol, loopback)"
    if [ "$GENERATE" -eq 1 ] && [ "$HAVE_OLLAMA" -eq 0 ]; then
        warn "--generate requested but Ollama is unavailable; running retrieval-only"
        GEN_LOCAL=()
    else
        GEN_LOCAL=("${GEN_FLAG[@]}")
    fi
    if "${BENCH[@]}" mcp --local \
            --warmup "$WARMUP" --repetitions "$REPETITIONS" --seed "$SEED" \
            "${GEN_LOCAL[@]+"${GEN_LOCAL[@]}"}" \
            --results "$RESULTS_DIR/raw_results.jsonl"; then
        record local_mcp OK "control arm: protocol cost without network distance"
    else
        record local_mcp FAILED "see output above"
    fi
else
    record local_mcp SKIPPED "not selected"
fi

# ---------------------------------------------------------------------------
# Experiment A - arm 2: hosted NVIDIA CUDA MCP
# ---------------------------------------------------------------------------
if selected nvidia_mcp; then
    head1 "Experiment A, arm 2 - nvidia_mcp (hosted NVIDIA CUDA MCP)"
    if [ "$HAVE_NVIDIA" -eq 0 ]; then
        warn "endpoint unreachable or unauthenticated - arm skipped, nothing fabricated"
        record nvidia_mcp SKIPPED "endpoint unreachable; set NVIDIA_CUDA_MCP_TOKEN"
    elif "${BENCH[@]}" mcp \
            --warmup "$WARMUP" --repetitions "$REPETITIONS" --seed "$SEED" \
            "${GEN_FLAG[@]+"${GEN_FLAG[@]}"}" \
            --results "$RESULTS_DIR/raw_results.jsonl"; then
        record nvidia_mcp OK "hosted endpoint over the public internet"
    else
        record nvidia_mcp FAILED "see output above"
    fi
else
    record nvidia_mcp SKIPPED "not selected"
fi

# ---------------------------------------------------------------------------
# Experiment A - arm 3: MPI + Ollama
# ---------------------------------------------------------------------------
if selected mpi_ollama; then
    head1 "Experiment A, arm 3 - mpi_ollama (MPI pipeline, local model)"
    if [ "$HAVE_OLLAMA" -eq 0 ]; then
        warn "Ollama unavailable - running the inference-free self-test instead"
        info "self-test validates the MPI plumbing; it is tagged mpi_selftest"
        info "and the analyser refuses to treat it as benchmark data"
        if "${BENCH[@]}" selftest --nranks "$NRANKS" --repetitions "$REPETITIONS" \
                --results "$RESULTS_DIR/selftest_results.jsonl"; then
            record mpi_ollama SKIPPED "no Ollama; plumbing self-test ran instead"
        else
            record mpi_ollama FAILED "self-test did not complete"
        fi
    elif "${BENCH[@]}" mpi --nranks "$NRANKS" \
            --warmup "$WARMUP" --repetitions "$REPETITIONS" --seed "$SEED" \
            --results "$RESULTS_DIR/raw_results.jsonl"; then
        record mpi_ollama OK "coordinator + Ollama agent + CUDA tool worker"
    else
        record mpi_ollama FAILED "see output above"
    fi
else
    record mpi_ollama SKIPPED "not selected"
fi

# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
head1 "Analysis"
"${BENCH[@]}" analyze --results-dir "$RESULTS_DIR"
ANALYZE_RC=$?

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
head1 "Summary"
printf '  %-12s %-9s %s\n' "ARM" "STATUS" "NOTE"
while IFS=$'\t' read -r arm status note; do
    case "$status" in
        OK)      printf '  %-12s %s%-9s%s %s\n' "$arm" "$GREEN"  "$status" "$RESET" "$note" ;;
        SKIPPED) printf '  %-12s %s%-9s%s %s\n' "$arm" "$YELLOW" "$status" "$RESET" "$note" ;;
        *)       printf '  %-12s %s%-9s%s %s\n' "$arm" "$RED"    "$status" "$RESET" "$note" ;;
    esac
done <"$STATUS_FILE"

RAN=$(grep -c $'\tOK\t' "$STATUS_FILE")
echo
printf '  %s of 4 arms produced measurements.\n' "$RAN"
printf '  outputs: %s/\n' "$RESULTS_DIR"
printf '    analysis_report.txt   summary.csv   query_results.csv\n'
printf '    transport_summary.csv figures/*.png figures/*.pdf\n'

if grep -q $'^local_mcp\tOK' "$STATUS_FILE" && grep -q $'^mpi_ollama\tOK' "$STATUS_FILE"; then
    echo
    printf '  %sRead local_mcp vs mpi_ollama first.%s Those two arms share a host,\n' "$BOLD" "$RESET"
    printf '  a corpus and a protocol workload, so their difference is middleware.\n'
    printf '  nvidia_mcp vs mpi_ollama compares whole deployments and is dominated\n'
    printf '  by network location rather than by MPI.\n'
fi

if grep -q $'\tFAILED\t' "$STATUS_FILE"; then exit 1; fi
exit "$ANALYZE_RC"
