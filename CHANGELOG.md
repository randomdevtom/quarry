# Changelog

## Unreleased

- install: a plain copy of main in `~/.local/share/quarry` instead of a git clone in `~/quarry`;
  updates download the new version, build it beside the installed one and swap only when the
  build works; older installs move there on their next update. `quarry uninstall`
- models: `quarry pull` saves to `~/models/quarry` (was `~/.quarry/models`, still read); the
  server's pid and log without systemd are in `~/.local/state/quarry`
- update: a development clone on a branch that isn't on GitHub follows main
- menu: Settings (expert cache, context size, vision on/off, port, prompt cache on disk,
  automatic updates on/off), with one restart prompt when you leave; menu descriptions that
  span several lines no longer leave copies of the title behind
- server: every response says `Connection: close`, so clients don't reuse a connection Quarry
  has closed ("server closed idle connection")
- every GGUF quant type: IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS, Q2_K,
  Q5_1, TQ1_0/TQ2_0, MXFP4/NVFP4, BF16, ... run through ggml-cpu's kernels (Quarry's own kernels
  stay for Q3_K..Q6_K and Q4_0/Q4_1/Q5_0/Q8_0), on all architectures; qwen3moe no longer reads
  other types as Q6_K. A model with a type the build cannot run fails up front with one clear
  message, and the menu and `quarry list` leave such models out. `tests/test_gq.c` in `make test`
- `quarry-info`: right sizes for every type (IQ files were reported far too small), and a
  `types:` line
- vision: a projector next to a model is used only when its name matches the model's and its
  width is the model's; it no longer picks another model's mmproj from the same folder
- Ollama: models of the system service are found (Arch: OLLAMA_MODELS=/var/lib/ollama, read
  from the service's environment too)
- `QUARRY_MODEL_DIRS` (environment or quarry.env, colon-separated) and "Add a model folder" in
  the menu; `--help` lists every architecture
- installer: one command, no questions (service and hourly updates on by default; --tailscale and --opencode only when asked)
- updates: `quarry update` (or `./install.sh --update`) pulls, rebuilds (llama.cpp only when its
  pinned version changed) and restarts the service once it has been idle for 10 minutes; the
  installer offers an hourly automatic check (systemd user timer). Clones with local changes
  are left alone. `/v1/stats` reports `idle_s`
- installer: a missing option value (`--model` with nothing after it) no longer stops with
  "`$2: unbound variable`"; `curl ... | bash` works (it no longer fails on
  "`BASH_SOURCE[0]: unbound variable`": it clones to `~/quarry` and asks its questions on the
  terminal); `--name=value` options; ports, context and cache sizes are checked; a relative
  `--model` path is made absolute for the service; `lfm2moe` and `laguna` models are accepted;
  a model from an old config that is gone is skipped; refuses to run as root
- New architecture: LFM2 MoE (`lfm2moe`, e.g. LFM2.5-8B-A1B): 13.7-14.1 tok/s generation and
  38 tok/s prompts on the test laptop (llama.cpp: 12.4 / 35.7), logits match llama.cpp.
  Its chat template, thinking, and tool calls in LFM's pythonic format
- Q4_K/Q5_K kernels: scales unpacked in registers (a store-forwarding stall on every block)
- Q6_K kernel rewritten at 512 bits
- `Q4_KR`: Q4_K reordered in place at load for a cheaper dot, and exact batched integer
  matmuls for Q4_KR/Q6_K
- expert cache: optional per-part hook after a read (used for the in-place repack)
- non-streamed replies include `reasoning_content`
- `tests/test_kquants.c`: K-quant kernels on random blocks (runs in `make test`, no model
  needed); `tests/test_lfm.c`: logits against a llama.cpp reference

## v0.3.0 (2026-11-23)

- Chat page: replies keep generating on the server when the phone sleeps or the tab is
  closed, and the page picks them up again on reload (`/v1/job`, `/v1/job?partial=1`,
  `/v1/job?last=1`)
- Qwen3.5/3.6: faster prompt processing (~32 tok/s at 4K tokens), blocked attention,
  vectorized softmax, batched routing; all 8 experts by default
- Adaptive MTP drafting: drafts only while acceptance stays above ~65%
- Images for Qwen3.5/3.6 (llama.cpp's libmtmd); prompt state reused across turns
- `developer` role accepted as `system`
- Inkling 2: fixed-order expert sum, `QUARRY_TOPK`
- New logo

## v0.2.0 (2026-11-22)

- New architectures: Inkling 2 (`inkling2_loop`), Qwen3.5/3.6 MoE (`qwen35moe`) with MTP
  speculative decoding, Mellum 2.1 (`mellum`)
- Q4_0/Q4_1 kernels, packed expert file
- Tool calling, fp16 KV cache
- Built-in chat page, installer, `/v1/stats`, `/v1/cancel`
- Reasoning streamed as `reasoning_content`

## v0.1.0 (2026-11-22)

- First release: Qwen3-MoE on the CPU with an SSD-backed expert cache, next-layer expert
  prefetch, OpenAI-compatible API
