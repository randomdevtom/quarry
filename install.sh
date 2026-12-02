#!/usr/bin/env bash
# Quarry installer: checks the machine, builds everything, gets a model, picks settings for
# your RAM, and (optionally) runs Quarry as a background service with Tailscale and opencode.
#
#   ./install.sh                 interactive
#   curl -fsSL https://raw.githubusercontent.com/randomdevtom/quarry/main/install.sh | bash
#                                the same, without cloning first (clones to ~/quarry)
#   ./install.sh --yes           accept the defaults (download the default model, install the service)
#   ./install.sh --model PATH    use a GGUF you already have
#   ./install.sh --update        update: pull the latest version, rebuild, restart the service when idle
#                                (the same as 'quarry update'; also what automatic updates run)
#   ./install.sh --uninstall     remove the service, config and links (keeps models and the build)
#
# Options: --port N (8090)  --ctx N (16384)  --cache GB|auto (auto)  --models-dir DIR (~/models/quarry)
#          --no-service  --tailscale / --no-tailscale  --opencode / --no-opencode  --yes
#          --auto-update / --no-auto-update (hourly check, restarts only after 10 idle minutes)
# Options also take the --name=value form.
set -euo pipefail

REPO_URL="https://github.com/randomdevtom/quarry"
LLAMA_REPO="https://github.com/ggml-org/llama.cpp.git"
LLAMA_COMMIT="e6d624b9a4b95c6b52f5ca384d70b75581f9821a"   # tested with this version (tokenizer only)
DEFAULT_MODEL_URL="https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF/resolve/main/Qwen3.8-35B-A3B-Q3_K_M.gguf"
DEFAULT_MODEL_NAME="Qwen3.8-35B-A3B-Q3_K_M.gguf"
CONF_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/quarry"
CONF="$CONF_DIR/quarry.env"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
BIN_LINK="$HOME/.local/bin/quarry"
ARCHS="qwen35moe qwen3moe mellum lfm2moe laguna inkling2_loop"   # what Quarry runs

MODEL="" PORT=8090 CTX=16384 CACHE="" MODELS_DIR="$HOME/models/quarry"
YES=0 SERVICE=ask TAILSCALE=ask OPENCODE=ask UNINSTALL=0 AUTOUPDATE=ask UPDATE=0 FORCE=0 AFTER_PULL=0
IDLE_RESTART=600   # automatic updates restart the server only after this many seconds without requests

# ---------- output helpers ----------
if [ -t 1 ]; then B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; O=$'\e[38;5;179m'; N=$'\e[0m'; else B= D= G= Y= R= O= N=; fi
step() { printf '\n%s==>%s %s%s%s\n' "$O" "$N" "$B" "$*" "$N"; }
ok()   { printf '   %s✓%s %s\n' "$G" "$N" "$*"; }
warn() { printf '   %s!%s %s\n' "$Y" "$N" "$*"; }
die()  { printf '\n%s✗ %s%s\n' "$R" "$*" "$N" >&2; exit 1; }
ask()  {   # ask "question" default(y/n) -> 0 for yes
  local q="$1" def="$2" a=""
  if [ "$YES" = 1 ] || [ ! -t 0 ]; then [ "$def" = y ]; return; fi
  read -r -p "   $q [$( [ "$def" = y ] && echo Y/n || echo y/N )] " a || true
  a="${a:-$def}"; [[ "$a" =~ ^[Yy] ]]
}
usage() {
  cat <<'HELP'
Quarry installer

  ./install.sh                 interactive
  ./install.sh --yes           accept the defaults (download the default model, install the service)
  ./install.sh --model PATH    use a GGUF you already have
  ./install.sh --update        pull the latest version, rebuild, restart the service when idle
  ./install.sh --uninstall     remove the service, config and links (keeps models and the build)

Options:
  --model PATH       GGUF model to serve (default: download Qwen3.8-35B-A3B Distill Q3_K_M, 17.7 GB)
  --models-dir DIR   where downloaded models go (default: ~/models/quarry)
  --port N           HTTP port (default: 8090)
  --ctx N            context size in tokens (default: 16384)
  --cache GB|auto    RAM for the expert cache (default: auto, from your RAM)
  --no-service       don't install the systemd user service
  --tailscale, --no-tailscale   share the chat on your tailnet (asked if Tailscale is logged in)
  --opencode, --no-opencode     add Quarry as an opencode provider (asked if opencode is installed)
  --auto-update, --no-auto-update   check for updates every hour (systemd timer); the server is
                     restarted only after 10 minutes without requests, never in the middle of one
  --force            with --update: rebuild and restart even when already up to date
  --yes, -y          don't ask, take the defaults

Every option also works as --name=value. No environment variables are needed.
HELP
}

[ "${EUID:-$(id -u)}" -ne 0 ] || die "run the installer as your own user, not as root or with sudo (it installs into your home folder)"

# ---------- find the source tree (clone it when run through curl | bash) ----------
SRC="${BASH_SOURCE[0]:-}"
ROOT=""
if [ -n "$SRC" ] && [ -f "$SRC" ]; then ROOT="$(cd "$(dirname "$SRC")" && pwd)"; fi
if [ -z "$ROOT" ] || [ ! -d "$ROOT/quarry/src" ]; then
  case " $* " in *" -h "*|*" --help "*) usage; exit 0 ;; esac
  DEST="${QUARRY_DIR:-$HOME/quarry}"
  command -v git >/dev/null || die "git is needed to download Quarry (install git, then run this again)"
  if [ -d "$DEST/.git" ]; then
    printf 'Updating Quarry in %s\n' "$DEST"
    git -C "$DEST" pull -q --ff-only || printf '   (could not update %s; using it as it is)\n' "$DEST"
  elif [ -e "$DEST" ]; then
    die "$DEST exists but is not a Quarry clone; move it, or set QUARRY_DIR=/other/folder"
  else
    printf 'Downloading Quarry to %s\n' "$DEST"
    git clone -q --depth 1 "$REPO_URL" "$DEST"
  fi
  # piped scripts read the pipe as stdin: give the installer the terminal back for its questions
  if [ -r /dev/tty ] && [ -w /dev/tty ] && { : </dev/tty; } 2>/dev/null; then exec bash "$DEST/install.sh" "$@" </dev/tty; fi
  exec bash "$DEST/install.sh" "$@"
fi
QDIR="$ROOT/quarry"
LLAMA_DIR="$ROOT/vendor/llama.cpp"

# ---------- options ----------
while [ $# -gt 0 ]; do
  arg="$1"; shift
  if [[ "$arg" == --*=* ]]; then set -- "${arg#*=}" "$@"; arg="${arg%%=*}"; fi
  case "$arg" in
    --model|--port|--ctx|--cache|--models-dir)
      { [ $# -gt 0 ] && [ -n "$1" ] && [[ "$1" != --* ]]; } || die "$arg needs a value, e.g. $arg $(case "$arg" in --model) echo ~/models/model.gguf;; --models-dir) echo ~/models;; --cache) echo 6;; --ctx) echo 32768;; *) echo 8090;; esac) (see --help)"
      val="$1"; shift ;;
  esac
  case "$arg" in
    --model) MODEL="$val" ;;
    --port) PORT="$val" ;;
    --ctx) CTX="$val" ;;
    --cache) CACHE="$val" ;;
    --models-dir) MODELS_DIR="$val" ;;
    --no-service) SERVICE=no ;;
    --tailscale) TAILSCALE=yes ;;
    --opencode) OPENCODE=yes ;;
    --no-tailscale) TAILSCALE=no ;;
    --no-opencode) OPENCODE=no ;;
    --yes|-y) YES=1 ;;
    --uninstall) UNINSTALL=1 ;;
    --update) UPDATE=1 ;;
    --after-pull) UPDATE=1; AFTER_PULL=1 ;;   # internal: the updated script continues the update
    --force) FORCE=1 ;;
    --auto-update) AUTOUPDATE=yes ;;
    --no-auto-update) AUTOUPDATE=no ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option '$arg' (see --help)" ;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || die "--port must be a number from 1 to 65535, not '$PORT'"
[[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -ge 512 ] || die "--ctx must be a number of tokens (512 or more), not '$CTX'"
[ "$CACHE" = auto ] && CACHE=""
[ -z "$CACHE" ] || [[ "$CACHE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--cache must be a size in GB (like 6 or 6.5) or auto, not '$CACHE'"
# paths go into the service config, which runs from another folder: make them absolute
abspath() { local p="$1"; case "$p" in "~") p="$HOME" ;; "~/"*) p="$HOME/${p#\~/}" ;; esac; case "$p" in /*) ;; *) p="$PWD/$p" ;; esac; printf '%s' "$p"; }
[ -z "$MODEL" ] || MODEL="$(abspath "$MODEL")"
MODELS_DIR="$(abspath "$MODELS_DIR")"

# ---------- build steps (install and update) ----------
build_llama() {
  local have=""
  [ -d "$LLAMA_DIR/.git" ] && have="$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null || true)"
  if [ -f "$LLAMA_DIR/build/bin/libllama.so" ] && [ -f "$LLAMA_DIR/build/bin/libmtmd.so" ] && { [ -z "$have" ] || [ "$have" = "$LLAMA_COMMIT" ]; }; then
    ok "already built ($LLAMA_DIR)"
    return
  fi
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    mkdir -p "$LLAMA_DIR"
    git -C "$LLAMA_DIR" init -q
    git -C "$LLAMA_DIR" remote add origin "$LLAMA_REPO"
  fi
  git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$LLAMA_COMMIT"
  git -C "$LLAMA_DIR" checkout -q FETCH_HEAD
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_CURL=OFF >/dev/null
  printf '   %sthis takes a few minutes…%s\n' "$D" "$N"
  cmake --build "$LLAMA_DIR/build" --target llama mtmd -j "$(nproc)" >/dev/null
  ok "built libllama and libmtmd (images)"
}
build_quarry() {
  make -C "$QDIR" -j "$(nproc)" >/dev/null
  ok "built $QDIR/build/quarry"
}

# restart the service on the new build, but only when nobody is using it: Quarry answers
# /v1/stats only between requests, and says how long it has been idle
restart_when_idle() {
  { command -v systemctl >/dev/null && systemctl --user is-active -q quarry.service 2>/dev/null; } || return 0
  local since bin port stats idle
  since="$(date -d "$(systemctl --user show quarry.service -p ActiveEnterTimestamp --value)" +%s 2>/dev/null || echo 0)"
  bin="$(stat -L -c %Y "$QDIR/build/quarry" 2>/dev/null || echo 0)"
  if [ "$bin" -le "$since" ] && [ "$FORCE" = 0 ]; then ok "the service already runs this build"; return 0; fi
  port="$(sed -n 's/^QUARRY_PORT=//p' "$CONF" 2>/dev/null | tail -1)"; port="${port:-8090}"
  if ! stats="$(curl -fsm 3 "http://127.0.0.1:$port/v1/stats" 2>/dev/null)"; then
    ok "Quarry is busy: it restarts on the new build at a later check (or now: systemctl --user restart quarry)"
    return 0
  fi
  idle="$(printf '%s' "$stats" | sed -n 's/.*"idle_s":\([0-9]*\).*/\1/p')"
  if [ -z "$idle" ]; then
    ok "restart it on the new build when it is free: systemctl --user restart quarry"
  elif [ "$idle" -ge "$IDLE_RESTART" ] || [ "$FORCE" = 1 ]; then
    systemctl --user restart quarry.service
    ok "restarted the service on the new build"
  else
    ok "Quarry was used ${idle}s ago: it restarts on the new build after $((IDLE_RESTART / 60)) idle minutes"
  fi
}

# ---------- update ----------
if [ "$UPDATE" = 1 ]; then
  cd "$ROOT"
  if [ "$AFTER_PULL" = 0 ]; then
    printf '%s\n' "$(date '+%F %T') Quarry update"
    [ -d .git ] || die "$ROOT is not a git clone: update by installing again (git clone $REPO_URL)"
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      ok "$ROOT has local changes: not updating (commit or stash them first)"; exit 0
    fi
    branch="$(git rev-parse --abbrev-ref HEAD)"
    [ "$branch" != HEAD ] || { ok "$ROOT is not on a branch: not updating"; exit 0; }
    git fetch -q origin "$branch" || die "could not reach $REPO_URL"
    old="$(git rev-parse HEAD)" new="$(git rev-parse FETCH_HEAD)"
    if [ "$old" = "$new" ]; then
      ok "up to date ($(git log -1 --format='%h %s'))"
      [ "$FORCE" = 1 ] || { restart_when_idle; exit 0; }
    elif git merge-base --is-ancestor "$old" "$new"; then
      git merge -q --ff-only FETCH_HEAD
      ok "updated: $(git rev-list --count "$old..$new") new commit(s), now $(git log -1 --format='%h %s')"
    else
      ok "this clone has commits that are not on GitHub: not updating"; exit 0
    fi
    # the new version of this script finishes the job (its build steps may have changed)
    args=(--after-pull); [ "$FORCE" = 1 ] && args+=(--force)
    exec bash "$ROOT/install.sh" "${args[@]}"
  fi
  step "Building"
  build_llama
  build_quarry
  step "Service"
  restart_when_idle
  exit 0
fi

printf '%s\n' "${O}  ▬▬▬▬▬▬▬${N}" "${O}   ▬▬▬▬▬ ${N}  ${B}Quarry${N} installer" "${O}    ▬▬▬  ${N}  ${D}MoE models bigger than your RAM, on the CPU${N}"

# ---------- uninstall ----------
if [ "$UNINSTALL" = 1 ]; then
  step "Removing the Quarry service and config"
  if command -v systemctl >/dev/null && systemctl --user list-unit-files quarry.service >/dev/null 2>&1; then
    systemctl --user disable --now quarry.service 2>/dev/null || true
  fi
  systemctl --user disable --now quarry-update.timer 2>/dev/null || true
  rm -f "$UNIT_DIR/quarry.service" "$UNIT_DIR/quarry-update.service" "$UNIT_DIR/quarry-update.timer" && systemctl --user daemon-reload 2>/dev/null || true
  [ -L "$BIN_LINK" ] && rm -f "$BIN_LINK"
  rm -rf "$CONF_DIR"
  ok "done (models in $MODELS_DIR and the build in $ROOT are kept)"
  exit 0
fi

# ---------- 1. machine check ----------
step "Checking this machine"
[ "$(uname -s)" = Linux ] || die "Quarry runs on Linux only"
[ "$(uname -m)" = x86_64 ] || die "Quarry needs an x86-64 CPU"
grep -qw avx512_vnni /proc/cpuinfo || die "this CPU has no AVX-512 VNNI (needs Intel Ice Lake or newer, or AMD Zen 4 or newer)"
ok "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//') (AVX-512 VNNI)"
MEM_GB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
ok "RAM: ${MEM_GB} GB"
missing=()
for t in gcc g++ make cmake git curl python3; do command -v "$t" >/dev/null || missing+=("$t"); done
if [ ${#missing[@]} -gt 0 ]; then
  hint="install them with your package manager"
  command -v pacman >/dev/null && hint="sudo pacman -S --needed base-devel cmake git curl python"
  command -v apt-get >/dev/null && hint="sudo apt install build-essential cmake git curl python3"
  command -v dnf >/dev/null && hint="sudo dnf install gcc gcc-c++ make cmake git curl python3"
  die "missing tools: ${missing[*]}  ->  $hint"
fi
echo 'int main(void){return 0;}' | gcc -fopenmp -x c - -o /dev/null 2>/dev/null || die "gcc has no OpenMP support (install libgomp)"
ok "build tools: gcc $(gcc -dumpversion), cmake, git, curl"

# ---------- 2. llama.cpp (tokenizer library) ----------
step "Building the tokenizer and image libraries (llama.cpp)"
build_llama

# ---------- 3. Quarry ----------
step "Building Quarry"
build_quarry
mkdir -p "$(dirname "$BIN_LINK")"
ln -sf "$QDIR/build/quarry" "$BIN_LINK"
ok "linked $BIN_LINK"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) warn "add ~/.local/bin to your PATH to run 'quarry' from anywhere";; esac

# ---------- 4. model ----------
step "Model"
if [ -z "$MODEL" ] && [ -f "$CONF" ]; then
  # the model of an earlier install, if it is still there (read the line, don't run the file)
  prev="$(sed -n 's/^QUARRY_MODEL=//p' "$CONF" | tail -1 | sed 's/^"\(.*\)"$/\1/')"
  if [ -n "$prev" ] && [ -f "$prev" ]; then MODEL="$prev"; elif [ -n "$prev" ]; then warn "the model of the last install is gone ($prev)"; fi
fi
if [ -n "$MODEL" ]; then
  [ -f "$MODEL" ] || die "model not found: $MODEL"
  ok "using $MODEL"
else
  MODEL="$MODELS_DIR/$DEFAULT_MODEL_NAME"
  if [ -f "$MODEL" ] && [ ! -f "$MODEL.part" ]; then
    ok "found $MODEL"
  else
    echo "   Default model: Qwen3.8-35B-A3B Distill, Q3_K_M (17.7 GB, a Qwen3.6-35B-A3B fine-tune)."
    ask "Download it to $MODELS_DIR?" y || die "no model. Rerun with --model /path/to/model.gguf"
    mkdir -p "$MODELS_DIR"
    free_gb=$(df -BG --output=avail "$MODELS_DIR" | tail -1 | tr -dc 0-9)
    [ "${free_gb:-0}" -ge 18 ] || die "only ${free_gb} GB free in $MODELS_DIR, 18 GB needed"
    curl -L --fail -C - --progress-bar -o "$MODEL.part" "$DEFAULT_MODEL_URL"
    mv "$MODEL.part" "$MODEL"
    ok "downloaded $MODEL"
  fi
fi
ARCH="$("$QDIR/build/quarry-info" "$MODEL" 2>/dev/null | sed -n 's/^arch: \([^ ]*\).*/\1/p' | head -1)"
case " $ARCHS " in
  *" ${ARCH:-none} "*) ok "architecture: $ARCH" ;;
  *) die "unsupported model architecture '${ARCH:-unknown}' in $MODEL (Quarry runs: $ARCHS)" ;;
esac

# ---------- 5. settings for this machine ----------
step "Settings"
if [ -z "$CACHE" ]; then
  # leave ~6.5 GB for the OS, other apps, dense weights and buffers; the rest caches experts
  CACHE=$(awk -v m="$MEM_GB" 'BEGIN { c = m - 6.5; if (c < 1) c = 1; if (c > 48) c = 48; printf "%.1f", c }')
fi
ok "expert cache: ${CACHE} GB (of ${MEM_GB} GB RAM; change QUARRY_CACHE_GB in $CONF)"
ok "context: $CTX tokens, port: $PORT"
mkdir -p "$CONF_DIR"
cat > "$CONF" <<EOF
# Quarry settings (read by the quarry.service user unit). Restart after editing:
#   systemctl --user restart quarry
QUARRY_MODEL=$MODEL
QUARRY_PORT=$PORT
QUARRY_CTX=$CTX
QUARRY_CACHE_GB=$CACHE
EOF
ok "wrote $CONF"

# ---------- 6. background service ----------
step "Background service"
URL="http://127.0.0.1:$PORT/"
if [ "$SERVICE" != no ] && command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1 \
   && { [ "$SERVICE" = yes ] || ask "Run Quarry in the background now and at login (systemd user service)?" y; }; then
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/quarry.service" <<EOF
[Unit]
Description=Quarry local LLM server
After=network.target

[Service]
EnvironmentFile=$CONF
ExecStart=$QDIR/build/quarry serve -m \${QUARRY_MODEL} --host 127.0.0.1 --port \${QUARRY_PORT} -c \${QUARRY_CTX}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  # a server started by hand on the same port would block the service
  if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && ! systemctl --user is-active -q quarry.service; then
    warn "something is already serving on port $PORT; stop it (e.g. pkill -x quarry) and run: systemctl --user restart quarry"
    systemctl --user enable -q quarry.service
  else
    systemctl --user enable -q --now quarry.service
    printf '   %sloading the model…%s' "$D" "$N"
    for _ in $(seq 1 180); do curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; printf '.'; done; echo
    curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && ok "running at $URL" || warn "not answering yet; check: journalctl --user -u quarry -f"
  fi
  SERVICE=yes
else
  SERVICE=no
  ok "skipped. Start it by hand: quarry serve -m \"$MODEL\" --port $PORT -c $CTX"
fi

# ---------- automatic updates ----------
step "Updates"
AUTO=no
if command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1 \
   && { [ "$AUTOUPDATE" = yes ] || { [ "$AUTOUPDATE" = ask ] && ask "Keep Quarry up to date automatically (hourly check; restarts only when idle)?" y; }; }; then
  mkdir -p "$UNIT_DIR"
  cat > "$UNIT_DIR/quarry-update.service" <<UNIT
[Unit]
Description=Quarry update check
After=network-online.target

[Service]
Type=oneshot
Nice=10
ExecStart=/usr/bin/env bash "$ROOT/install.sh" --update
UNIT
  cat > "$UNIT_DIR/quarry-update.timer" <<UNIT
[Unit]
Description=Check for Quarry updates every hour

[Timer]
OnBootSec=15min
OnUnitActiveSec=1h
RandomizedDelaySec=10min
Persistent=true

[Install]
WantedBy=timers.target
UNIT
  systemctl --user daemon-reload
  systemctl --user enable -q --now quarry-update.timer
  AUTO=yes
  ok "on: checks hourly (log: journalctl --user -u quarry-update); turn off: systemctl --user disable --now quarry-update.timer"
else
  if [ "$AUTOUPDATE" = no ]; then systemctl --user disable --now quarry-update.timer 2>/dev/null || true; fi
  ok "off; update by hand with: quarry update"
fi

# ---------- 7. Tailscale (other devices) ----------
step "Tailscale"
TS_URL=""
if ! command -v tailscale >/dev/null; then
  ok "not installed; skipped (Quarry stays on this machine)"
elif ! tailscale status >/dev/null 2>&1; then
  warn "installed but not logged in. After 'sudo tailscale up', run: tailscale serve --bg $PORT"
elif [ "$TAILSCALE" = yes ] || { [ "$TAILSCALE" = ask ] && ask "Share the chat with your tailnet (HTTPS, tailnet only)?" n; }; then
  if tailscale serve --bg "$PORT" >/dev/null 2>&1 || sudo tailscale serve --bg "$PORT" >/dev/null 2>&1; then
    TS_URL="https://$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')/"
    ok "available on your tailnet at $TS_URL"
  else
    warn "tailscale serve failed; run it yourself: sudo tailscale serve --bg $PORT"
  fi
else
  ok "skipped"
fi

# ---------- 8. opencode ----------
step "opencode"
OC="${XDG_CONFIG_HOME:-$HOME/.config}/opencode/opencode.json"
if [ "$OPENCODE" = yes ] || { [ "$OPENCODE" = ask ] && command -v opencode >/dev/null && ask "Add Quarry as a provider in opencode?" y; }; then
  mkdir -p "$(dirname "$OC")"
  [ -f "$OC" ] && cp "$OC" "$OC.bak.$(date +%s)"
  python3 - "$OC" "$PORT" "$CTX" "$(basename "$MODEL" .gguf)" <<'PY'
import json, os, sys
path, port, ctx, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = {}
if os.path.exists(path):
    with open(path) as f:
        cfg = json.load(f)
cfg.setdefault("$schema", "https://opencode.ai/config.json")
cfg.setdefault("provider", {})["quarry"] = {
    "npm": "@ai-sdk/openai-compatible",
    "name": "Quarry (local)",
    "options": {"baseURL": f"http://127.0.0.1:{port}/v1"},
    "models": {"quarry": {"name": f"{name} (Quarry)", "tool_call": True,
                          "limit": {"context": ctx, "output": 4096}}},
}
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
  ok "added provider 'quarry' to $OC (pick model quarry/quarry); backup saved next to it"
else
  ok "skipped"
fi

# ---------- done ----------
printf '\n%s%sQuarry is ready.%s\n' "$G" "$B" "$N"
[ "$SERVICE" = yes ] && echo "   Chat:      $URL"
[ -n "$TS_URL" ] && echo "   Tailnet:   $TS_URL"
echo "   API:       http://127.0.0.1:$PORT/v1  (OpenAI-compatible)"
echo "   Terminal:  quarry run -m \"$MODEL\""
echo "   Settings:  $CONF"
[ "$SERVICE" = yes ] && echo "   Logs:      journalctl --user -u quarry -f"
echo "   Update:    quarry update$( [ "$AUTO" = yes ] && echo "  (automatic: hourly)")"
echo "   Remove:    ./install.sh --uninstall"
