# breadsearch

Semantic document search for Bread OS. Type a concept, not a keyword, and get ranked hits from your documents.

This is **not** [breadbox](https://git.breadway.dev/Breadway/breadbox). breadsearch is document/meaning search over your files; breadbox is the app launcher (fuzzy `.desktop` launch). They are separate overlays with separate binaries, sockets, and keybinds, even though the search panel was originally forked from breadbox's launcher UI.

Two binaries in one Cargo workspace:

- **breadmill**: standalone search daemon. Watches configured directories and answers Unix socket queries. Choose lexical SQLite FTS5, hybrid FTS5 plus BGE, or the legacy Nomic/USearch engine.
- **breadsearch**: GTK4 overlay GUI. Queries breadmill via the Unix socket and shows ranked results. Press Enter to open a file, Ctrl+Enter to reveal its folder, Esc to close. Bind it to a hotkey (e.g. Super+/) and invoke it as a toggle.

## Headless builds

Build just the backend, without GTK:

```sh
cargo build --locked --release -p breadmill                     # lexical, no model or ORT
cargo build --locked --release -p breadmill --features semantic # hybrid, CPU
target/release/breadmill fetch-bge                              # hybrid only
```

In the `[search]` section of `~/.config/breadsearch/config.toml`, set `engine` to `"hybrid"`, `"lexical"` or `"legacy"` and restart breadmill. Every build defaults to `hybrid`; one compiled without `semantic` answers with keywords only. The `[model]` table and accelerator flags are legacy settings: passing `--npu`, `--rocm`, `--cuda` or `--openvino` selects the legacy engine, while `backend` in the config needs `engine = "legacy"` as well. `fetch-model` follows the selected engine; `fetch-bge` always targets the pinned BGE-small-en-v1.5 INT8 export. Only the fetch commands download weights.

The first run rebuilds from original documents into a separate `fts2-*.sqlite` file in the state directory. Allow space for both generations. Lexical edits commit before embedding. The CPU child starts on pending work, explicit load or demand. It embeds 448-token passages with 64-token overlap. `idle_seconds = 300` controls eviction (0 disables it). Explicit unload pauses backfill until a query or load. Missing weights, cold starts and semantic timeouts leave keyword search available. A first keyword-only response can miss synonyms; retry after `model_ready` and check `semantic_coverage`. A file that cannot be read is logged once and tried again when it changes, on `reindex` or after a restart.

**Upgrading from 0.3:** the first start builds the new index next to the old one, and bakery downloads the model. To go back, set `engine = "legacy"` and restart; the old model and index are left in place. Reindex if files changed in between.

The existing JSON socket returns file hits with extra `mode`, `degraded_reason` and `score_kind` fields. Lite scores use reciprocal rank fusion, not cosine thresholds. `indexed` counts files, `pending` counts documents awaiting embeddings in hybrid mode. Search is limited to 1,000 results and 16 literal keyword terms. Extracted text is capped at 4 MiB per document. Power settings govern scans and semantic backfill.

For a disposable two-document test, use `python3 breadmill/tests/lite.py target/release/breadmill lexical`. For a hybrid build after fetching BGE, use `TEST_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}" python3 breadmill/tests/lite.py target/release/breadmill hybrid`. The probe isolates config, socket and state, checks edits and restarts, and prints process-tree PSS and 30-request latency.

## Full build and legacy engine

System dependencies: `gtk4`, `gtk4-layer-shell`, `librsvg`.

```
cargo build --release --features full
```

Semantic and full builds download the CPU ONNX Runtime 1.28.0 library at build time and embed it in the binary. On first model load, breadmill installs it into `~/.cache/breadsearch/runtime/` and uses it by default, so no system `onnxruntime` package is required. Set `ORT_DYLIB_PATH` to override the bundled CPU runtime with a provider-enabled runtime for an optional accelerator.

Optional features:

| Feature | What it adds |
|---------|-------------|
| `npu`      | AMD XDNA NPU via VitisAI ONNX Runtime EP (requires Ryzen AI SDK) |
| `rocm`     | AMD iGPU via the MIGraphX ONNX Runtime EP (ROCm-backed) |
| `cuda`     | NVIDIA GPU via the CUDA ONNX Runtime EP |
| `openvino` | Intel iGPU/dGPU (Arc) via the OpenVINO ONNX Runtime EP |
| `full`     | All four of the above in one binary |

```
# NPU build
cargo build --release -p breadmill --features npu

# ROCm (AMD iGPU/dGPU) build
cargo build --release -p breadmill --features rocm

# CUDA (NVIDIA GPU) build
cargo build --release -p breadmill --features cuda

# OpenVINO (Intel iGPU/dGPU) build
cargo build --release -p breadmill --features openvino

# All backends in one binary (what the release build ships)
cargo build --release -p breadmill --features full
```

`rocm`/`cuda`/`npu`/`openvino` use `ort`'s `load-dynamic` mode. By default,
breadmill loads the bundled CPU runtime. To use an accelerator, set
`ORT_DYLIB_PATH` to a compatible ONNX Runtime build with that execution
provider compiled in. breadmill logs provider registration results at startup
(see [GPU backend notes](#gpu-backend-notes) below).

Because all four are dlopen-based, `full` doesn't require the NPU/ROCm/CUDA/
OpenVINO toolkits to be installed at build time; only at run time, and only
for whichever single backend you actually select via
`--npu`/`--rocm`/`--cuda`/`--openvino` or `backend` in config.toml. The
**released binaries are built with `full`**: same binary works CPU-only out
of the box, and can use NPU/ROCm/CUDA/OpenVINO acceleration when
`ORT_DYLIB_PATH` points to a matching provider-enabled ONNX Runtime, without
needing a different breadmill binary. An explicit `--npu`/`--rocm`/`--cuda`/`--openvino` flag always
overrides `backend` in config.toml, not the other way around.

## Setup

**1. Fetch the embedding model** (~34 MB, downloaded once from Hugging Face; bakery does this on install):

```
breadmill fetch-model
```

Model files are stored in `~/.cache/breadsearch/bge-small-en-v1.5/`. With `engine = "legacy"` the same command fetches Nomic (~550 MB) into `~/.cache/breadsearch/models/`.

**2. Enable the systemd user service:**

```
cp packaging/breadmill.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now breadmill
```

Or run it directly: `breadmill serve` (or just `breadmill`).

**3. Copy the example config** (optional, built-in defaults are used otherwise):

```
mkdir -p ~/.config/breadsearch
cp config.example.toml ~/.config/breadsearch/config.toml
```

## breadsearch (GUI)

```
breadsearch
```

Invoking again while running closes the window (PID-toggle). Bind to a hotkey in your compositor config.

Results show: filename/title, full path, and a snippet from the matching chunk.

User CSS overrides go in `~/.config/breadsearch/style.css`.

## breadmill (daemon / CLI)

```
# Start the daemon (also the default when called with no arguments)
breadmill serve

# Force a full re-index from scratch
breadmill reindex

# Download model files
breadmill fetch-model

# Query from the terminal
breadmill query "tax stuff"

# Show daemon status (chunks indexed, pending, model ready)
breadmill status

# Backend flags (requires the matching Cargo feature)
breadmill --npu
breadmill --rocm
breadmill --cuda
breadmill --openvino
```

## Config

`~/.config/breadsearch/config.toml`: all keys are optional; built-in defaults are shown.

```toml
[index]
roots        = ["~/Documents", "~/Projects", "~/.config/breadpad"]
extensions   = ["md", "txt", "org", "pdf", "odt", "docx"]
excludes     = []          # paths to skip (prefix match)
max_file_mb  = 10.0

[search]
engine       = "hybrid"    # "hybrid", "lexical" or "legacy"
idle_seconds = 300         # unload the hybrid model when idle; 0 keeps it
limit        = 10          # max results per query
snippet_len  = 200         # max characters in result snippet

[model]                    # legacy engine only
name         = "nomic-embed-text-v1.5"
dim          = 768
backend      = "cpu"       # "cpu", "npu", "rocm", "cuda", or "openvino"
```

`roots` and `excludes` support `~/` expansion. The index respects `.gitignore` files found during the walk.

### NPU backend

Set `backend = "npu"` in config (or pass `--npu`) when running a build compiled with `--features npu`. breadmill looks for the VitisAI EP config file in this order:

1. `$VAIP_CONFIG`
2. `~/.config/breadsearch/vaip_config.json`
3. `~/.local/share/ryzen-ai-1.7.1/voe-4.0-linux_x86_64/vaip_config.json`
4. `/etc/vaip_config.json`
5. `/opt/xilinx/vaip_config.json`

### GPU backend notes

`rocm`, `cuda`, and `openvino` need an ONNX Runtime that was built with the
matching execution provider. By default breadmill uses its bundled CPU
runtime; it does not discover a system runtime through the dynamic linker.
Set `ORT_DYLIB_PATH` to a provider-enabled library to opt into acceleration.

**ROCm (`--rocm` / `backend = "rocm"`)** targets ONNX Runtime's **MIGraphX**
execution provider, not the classic `ROCMExecutionProvider`. Distro
ROCm-enabled ONNX Runtime packages (e.g. Arch's `onnxruntime-rocm`) are
commonly built with `--use_migraphx` rather than `--use_rocm`, so this is the
EP that's actually available in practice; the classic ROCm EP needs a bespoke
`--use_rocm` build most distros don't package. Startup logs a
`Successfully registered `MIGraphXExecutionProvider`` line when it's really
active: check for it if in doubt, since a failed GPU EP registration falls
back to CPU silently at the ONNX Runtime level (breadmill's own log line is
only a statement of intent, not a confirmation).

MIGraphX JIT-compiles the model per distinct input sequence length and caches
the compiled kernel to disk (each compile takes ~60–120s and produces a
~500MB `.mxr` file). Set `ORT_MIGRAPHX_MODEL_CACHE_PATH=/path/to/cache` so
that cost is paid once per shape instead of on every daemon restart. Because
query text length varies, expect an occasional multi-second stall the first
time a new token length is seen: fine for background document indexing,
noticeable for interactive query embedding.

**CUDA (`--cuda` / `backend = "cuda"`)** targets the standard
`CUDAExecutionProvider` and needs a CUDA-enabled ONNX Runtime + a working
CUDA/cuDNN install. Unverified on real NVIDIA hardware in this repo: only
compile-checked, since development happened on an AMD-only machine.

**OpenVINO (`--openvino` / `backend = "openvino"`)** targets
`OpenVINOExecutionProvider` with `device_type = "GPU"`, covering both Intel
iGPUs and Arc dGPUs through the same EP (OpenVINO abstracts Intel's whole
hardware line, CPU/GPU/NPU, behind one provider and a device-type string).
Needs an OpenVINO-enabled ONNX Runtime and the OpenVINO runtime itself
installed. Its options go through a generic key/value FFI interface rather
than a fixed C struct (unlike MIGraphX's `OrtMIGraphXProviderOptions`), so it
should be less exposed to the kind of ABI-version-skew crash MIGraphX hit,
but that's inference from reading the EP's design, not something verified
against real Intel GPU hardware. Also unverified on real hardware in this
repo: only compile-checked, for the same reason as CUDA.

## Runtime paths

| Purpose | Path |
|---------|------|
| Config  | `~/.config/breadsearch/` |
| Index (SQLite; legacy adds HNSW) | `~/.local/state/breadsearch/` |
| Hybrid model cache | `~/.cache/breadsearch/bge-small-en-v1.5/` |
| Legacy model cache | `~/.cache/breadsearch/models/` |
| Unix socket | `$XDG_RUNTIME_DIR/breadmill.sock` |
