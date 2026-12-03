#!/usr/bin/env bash
# Quarry installer: one command, no questions. It checks the machine, builds Quarry, gets a
# model (the one you have, or the default download), sizes the expert cache to your RAM, runs
# Quarry as a background service, and turns on automatic updates.
#
#   curl -fsSL https://raw.githubusercontent.com/randomdevtom/quarry/main/install.sh | bash
#   ./install.sh                 the same, from a clone
#   ./install.sh --model PATH    use a GGUF you already have
#   ./install.sh --update        update now (the same as 'quarry update')
#   quarry uninstall             remove Quarry (keeps your models)
#
# Extras, only when asked: --tailscale  --opencode. Turn things off: --no-service  --no-auto-update.
# Settings: --port N  --ctx N  --cache GB|auto  --models-dir DIR (also as --name=value). --help lists all.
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
# an install for users is a snapshot of main (no git): $APP, with llama.cpp built once next to it
APP_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/quarry"
APP="$APP_HOME/app"
GH_API="${QUARRY_GH_API:-https://api.github.com/repos/randomdevtom/quarry}"            # (overridable for tests)
TARBALL="${QUARRY_TARBALL:-https://codeload.github.com/randomdevtom/quarry/tar.gz}"
ARCHS="qwen35moe qwen3moe mellum lfm2moe laguna inkling2_loop"   # what Quarry runs

MODEL="" PORT=8090 CTX=16384 CACHE="" MODELS_DIR="$HOME/models/quarry"
SERVICE=yes TAILSCALE=no OPENCODE=no UNINSTALL=0 AUTOUPDATE=yes UPDATE=0 FORCE=0 AFTER_PULL=0
IDLE_RESTART=600   # automatic updates restart the server only after this many seconds without requests

# ---------- output helpers ----------
if [ -t 1 ]; then B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; O=$'\e[38;5;179m'; N=$'\e[0m'; else B= D= G= Y= R= O= N=; fi
step() { printf '\n%s==>%s %s%s%s\n' "$O" "$N" "$B" "$*" "$N"; }
ok()   { printf '   %s✓%s %s\n' "$G" "$N" "$*"; }
warn() { printf '   %s!%s %s\n' "$Y" "$N" "$*"; }
die()  { printf '\n%s✗ %s%s\n' "$R" "$*" "$N" >&2; exit 1; }
# the newest commit on main (40 hex digits), or nothing
latest_sha() {
  local s
  s="$(curl -fsSL -m 20 -H "Accept: application/vnd.github.sha" "$GH_API/commits/main" 2>/dev/null)" || return 1
  [[ "$s" =~ ^[0-9a-f]{40}$ ]] && printf '%s' "$s"
}
# that commit's files into a fresh folder, with VERSION
fetch_snapshot() {
  rm -rf "$2" && mkdir -p "$2" || return 1
  curl -fsSL -m 600 "$TARBALL/$1" | tar -xz -C "$2" --strip-components=1 || { rm -rf "$2"; return 1; }
  printf '%s\n' "$1" > "$2/VERSION"
}
usage() {
  cat <<'HELP'
Quarry installer: one command, no questions.

  ./install.sh                 build, get a model, run it as a service, keep it updated
  ./install.sh --model PATH    use a GGUF you already have instead of downloading one
  ./install.sh --update        update now (the same as 'quarry update')
  quarry uninstall             remove Quarry (keeps your models); from a clone: ./install.sh --uninstall

Options (also as --name=value):
  --model PATH       GGUF to serve (default: the model of an earlier install, else download
                     Qwen3.8-35B-A3B Distill Q3_K_M, 17.7 GB)
  --models-dir DIR   where the default model is downloaded (default: ~/models/quarry)
  --port N           HTTP port (default: 8090)
  --ctx N            context size in tokens (default: 16384)
  --cache GB|auto    RAM for the expert cache (default: auto, from your RAM)
  --no-service       don't run Quarry as a background service
  --no-auto-update   don't check for updates every hour
  --tailscale        also share the chat on your tailnet (HTTPS, tailnet only)
  --opencode         also add Quarry as a provider in opencode
  --force            with --update: rebuild and restart even when already up to date
HELP
}

[ "${EUID:-$(id -u)}" -ne 0 ] || die "run the installer as your own user, not as root or with sudo (it installs into your home folder)"

# ---------- one install or update at a time (the hourly update timer vs. a manual run) ----------
if [ -z "${QUARRY_INSTALL_LOCKED:-}" ] && command -v flock >/dev/null; then
  mkdir -p "$APP_HOME"
  exec 9>"$APP_HOME/.lock"
  flock -n 9 || { printf 'Another Quarry install or update is running; try again when it is done.\n' >&2; exit 0; }
  export QUARRY_INSTALL_LOCKED=1   # kept by the exec'd snapshot installer below (it holds fd 9)
fi

# ---------- find the source tree (clone it when run through curl | bash) ----------
SRC="${BASH_SOURCE[0]:-}"
ROOT=""
if [ -n "$SRC" ] && [ -f "$SRC" ]; then ROOT="$(cd "$(dirname "$SRC")" && pwd)"; fi
if [ -z "$ROOT" ] || [ ! -d "$ROOT/quarry/src" ]; then
  case " $* " in *" -h "*|*" --help "*) usage; exit 0 ;; esac
  for t in curl tar; do command -v "$t" >/dev/null || die "$t is needed to download Quarry"; done
  printf 'Downloading Quarry to %s\n' "$APP"
  sha="$(latest_sha)" || die "could not reach $REPO_URL"
  fetch_snapshot "$sha" "$APP_HOME/new" || die "could not download Quarry from $REPO_URL"
  exec bash "$APP_HOME/new/install.sh" "$@"
fi
QDIR="$ROOT/quarry"
# a snapshot (users) or a git clone (development)
SNAP=0
[ -f "$ROOT/VERSION" ] && [ ! -d "$ROOT/.git" ] && SNAP=1
if [ "$SNAP" = 1 ]; then LLAMA_DIR="$APP_HOME/llama.cpp"; else LLAMA_DIR="$ROOT/vendor/llama.cpp"; fi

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
    --yes|-y) ;;   # kept for old commands: the installer never asks now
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
# build output goes to a log; on failure its end is shown (a bare "the build failed" says nothing)
BUILD_LOG="${XDG_STATE_HOME:-$HOME/.local/state}/quarry/build.log"
logged() {
  mkdir -p "$(dirname "$BUILD_LOG")"
  if ! "$@" >>"$BUILD_LOG" 2>&1; then
    printf '\n   %slast lines of %s:%s\n' "$D" "$BUILD_LOG" "$N" >&2
    tail -n 30 "$BUILD_LOG" | sed 's/^/   | /' >&2
    return 1
  fi
}
build_llama() {
  : >"$BUILD_LOG" 2>/dev/null || true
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
  logged cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_CURL=OFF || die "configuring llama.cpp failed (log: $BUILD_LOG)"
  printf '   %sthis takes a few minutes…%s\n' "$D" "$N"
  logged cmake --build "$LLAMA_DIR/build" --target llama mtmd -j "$(nproc)" || die "building llama.cpp failed (log: $BUILD_LOG)"
  ok "built libllama and libmtmd (images)"
}
build_quarry() {
  logged make -C "$QDIR" LLAMA_DIR="$LLAMA_DIR" -j "$(nproc)" || die "the build failed (log: $BUILD_LOG)"
  ok "built $QDIR/build/quarry"
}
# a snapshot is built in $APP_HOME/new; once it builds, it replaces $APP
promote() {
  [ "$ROOT" = "$APP_HOME/new" ] || return 0
  rm -rf "$APP_HOME/old"
  [ -d "$APP" ] && mv "$APP" "$APP_HOME/old"
  mv "$ROOT" "$APP"
  rm -rf "$APP_HOME/old"
  ROOT="$APP" QDIR="$APP/quarry"
  ok "installed in $APP ($(cut -c1-7 "$APP/VERSION"))"
}
# point the command, the service and the update timer at this install (an older install was a
# git clone in ~/quarry)
relink() {
  mkdir -p "$(dirname "$BIN_LINK")"
  ln -sf "$QDIR/build/quarry" "$BIN_LINK"
  local changed=0 u="$UNIT_DIR/quarry.service" t="$UNIT_DIR/quarry-update.service"
  if [ -f "$u" ] && ! grep -qF "ExecStart=$QDIR/build/quarry " "$u"; then
    sed -i -E "s#^ExecStart=[^ ]*/quarry/build/quarry #ExecStart=$QDIR/build/quarry #" "$u"; changed=1
  fi
  if [ -f "$t" ] && ! grep -qF "\"$ROOT/install.sh\"" "$t"; then
    sed -i -E "s#^ExecStart=/usr/bin/env bash \"[^\"]*/install\.sh\"#ExecStart=/usr/bin/env bash \"$ROOT/install.sh\"#" "$t"; changed=1
  fi
  if [ "$changed" = 1 ] && command -v systemctl >/dev/null; then systemctl --user daemon-reload 2>/dev/null || true; fi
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
    if [ "$SNAP" = 1 ] || { [ -d .git ] && [ "$(git rev-parse --is-shallow-repository 2>/dev/null)" = true ]; }; then
      # an install (a snapshot, or a clone made by an older installer, which becomes a snapshot)
      sha="$(latest_sha)" || die "could not reach $REPO_URL"
      have="$(cat VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || true)"
      if [ "$sha" = "$have" ] && [ "$ROOT" = "$APP" ]; then
        ok "up to date (${sha:0:7})"
        [ "$FORCE" = 1 ] || { restart_when_idle; exit 0; }
      fi
      fetch_snapshot "$sha" "$APP_HOME/new" || die "could not download Quarry from $REPO_URL"
      ok "downloaded ${sha:0:7}"
      args=(--after-pull); [ "$FORCE" = 1 ] && args+=(--force)
      exec bash "$APP_HOME/new/install.sh" "${args[@]}"
    fi
    # a development clone: git
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      ok "$ROOT has local changes: not updating (commit or stash them first)"; exit 0
    fi
    branch="$(git rev-parse --abbrev-ref HEAD)"
    [ "$branch" != HEAD ] || { ok "$ROOT is not on a branch: not updating"; exit 0; }
    # follow the branch's upstream; a local-only branch follows the same name on GitHub if it is
    # there, else main
    remote="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)"
    remote="${remote#origin/}"
    if [ -z "$remote" ] || [ "$remote" = "@{u}" ]; then
      heads="$(git ls-remote --heads origin 2>/dev/null)" || die "could not reach $REPO_URL"
      if grep -q "refs/heads/$branch\$" <<<"$heads"; then remote="$branch"; else remote=main; fi
    fi
    [ "$remote" = "$branch" ] || ok "branch $branch is not on GitHub: following $remote"
    git fetch -q origin "$remote" || die "could not reach $REPO_URL (or it has no branch $remote)"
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
  # an older installer's clone (shallow) that its old script just pulled: from here on it is a
  # snapshot install in $APP, built from the same commit
  if [ "$SNAP" = 0 ] && [ -d "$ROOT/.git" ] && [ "$(git -C "$ROOT" rev-parse --is-shallow-repository 2>/dev/null)" = true ]; then
    sha="$(git -C "$ROOT" rev-parse HEAD)"
    ok "moving Quarry from $ROOT to $APP"
    fetch_snapshot "$sha" "$APP_HOME/new" || die "could not download Quarry from $REPO_URL"
    args=(--after-pull); [ "$FORCE" = 1 ] && args+=(--force)
    exec bash "$APP_HOME/new/install.sh" "${args[@]}"
  fi
  step "Building"
  build_llama
  build_quarry
  promote
  relink
  [ -d "$HOME/quarry/.git" ] && [ "$ROOT" = "$APP" ] && ok "the old copy in ~/quarry is no longer used: you can delete it"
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
  if [ "$SNAP" = 1 ]; then
    rm -rf "$APP_HOME"
    ok "done (removed $APP_HOME; models in $MODELS_DIR are kept)"
  else
    ok "done (models in $MODELS_DIR and the build in $ROOT are kept)"
  fi
  exit 0
fi

# ---------- 1. machine check ----------
step "Checking this machine"
[ "$(uname -s)" = Linux ] || die "Quarry runs on Linux only"
[ "$(uname -m)" = x86_64 ] || die "Quarry needs an x86-64 CPU"
grep -qw avx512_vnni /proc/cpuinfo || die "this CPU has no AVX-512 VNNI, which Quarry needs: Intel Ice Lake/Tiger Lake/Rocket Lake laptops and desktops, Xeon (Ice Lake-SP or newer), or AMD Zen 4/Zen 5. Most Intel 12th-15th gen Core CPUs (Alder Lake and later) do not have AVX-512"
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
promote
relink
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
    echo "   Downloading the default model: Qwen3.8-35B-A3B Distill, Q3_K_M (17.7 GB) to $MODELS_DIR"
    echo "   (to use your own instead: Ctrl+C, then ./install.sh --model /path/to/model.gguf)"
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
   && [ "$SERVICE" = yes ]; then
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
   && [ "$AUTOUPDATE" = yes ]; then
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

# ---------- 7. Tailscale (other devices; only with --tailscale) ----------
TS_URL=""
if [ "$TAILSCALE" != yes ]; then
  :
elif step "Tailscale" && ! command -v tailscale >/dev/null; then
  warn "Tailscale is not installed; skipped"
elif ! tailscale status >/dev/null 2>&1; then
  warn "installed but not logged in. After 'sudo tailscale up', run: tailscale serve --bg $PORT"
else
  if tailscale serve --bg "$PORT" >/dev/null 2>&1 || sudo tailscale serve --bg "$PORT" >/dev/null 2>&1; then
    TS_URL="https://$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')/"
    ok "available on your tailnet at $TS_URL"
  else
    warn "tailscale serve failed; run it yourself: sudo tailscale serve --bg $PORT"
  fi
fi

# ---------- 8. opencode (only with --opencode) ----------
OC="${XDG_CONFIG_HOME:-$HOME/.config}/opencode/opencode.json"
if [ "$OPENCODE" = yes ]; then
  step "opencode"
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
fi

# ---------- done ----------
printf '\n%s%sQuarry is ready.%s\n' "$G" "$B" "$N"
[ "$SERVICE" = yes ] && echo "   Chat:      $URL"
[ -n "$TS_URL" ] && echo "   Tailnet:   $TS_URL"
echo "   API:       http://127.0.0.1:$PORT/v1  (OpenAI-compatible)"
case ":$PATH:" in
  *":$HOME/.local/bin:"*) echo "   Menu:      quarry   (chat, models, settings, apps)" ;;
  *) echo "   Menu:      $HOME/.local/bin/quarry   (chat, models, settings, apps; add ~/.local/bin to PATH for plain 'quarry')" ;;
esac
echo "   Models:    quarry pull qwen3.6:35b-a3b   ·   quarry list"
echo "   Settings:  $CONF"
[ "$SERVICE" = yes ] && echo "   Logs:      journalctl --user -u quarry -f"
echo "   Update:    quarry update$( [ "$AUTO" = yes ] && echo "  (automatic: hourly)")"
echo "   Remove:    quarry uninstall"
