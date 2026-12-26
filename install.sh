#!/bin/bash
set -u

# Run as yourself: under sudo, HOME is root's, so the token, the venv and the assets would land in /var/root and
# the clients run as you would never find them. The steps that need root ask for sudo themselves.
if [ "$(id -u)" = "0" ]; then
    echo "❌ Run ./install.sh as your own user, not with sudo." >&2
    exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODERUNNER_HOME="${CODERUNNER_HOME:-$HOME/.coderunner}"

# 1.3.1 and 1.4.1 fix image-load path traversal and symlink escapes.
CONTAINER_VERSION="1.5.0"
CONTAINER_INSTALLER="container-${CONTAINER_VERSION}-installer-signed.pkg"
download_url="https://github.com/apple/container/releases/download/${CONTAINER_VERSION}/${CONTAINER_INSTALLER}"

version_at_least() {
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]
}

install_container_tool() {
    echo "Downloading Apple 'container' $CONTAINER_VERSION..."
    if ! curl -fL -o "$CONTAINER_INSTALLER" "$download_url"; then
        echo "❌ Failed to download $download_url"
        exit 1
    fi
    # Without a terminal (an agent, an IDE task, a `!` command) sudo cannot ask for the password and fails
    # at once. Open the signed package in the macOS Installer instead, which asks for it in its own window.
    if [ ! -t 0 ] && ! sudo -n true 2>/dev/null; then
        open "$CONTAINER_INSTALLER"
        echo "The Apple 'container' $CONTAINER_VERSION installer is open in a window: finish it (it asks for your"
        echo "password there), then run ./install.sh again. The package is $(pwd)/$CONTAINER_INSTALLER."
        exit 1
    fi
    if ! sudo installer -pkg "$CONTAINER_INSTALLER" -target /; then
        rm -f "$CONTAINER_INSTALLER"
        echo "❌ Failed to install Apple 'container'."
        exit 1
    fi
    rm -f "$CONTAINER_INSTALLER"
}

CPUS="${CODERUNNER_CPUS:-4}"
MEMORY="${CODERUNNER_MEMORY:-}"
PROFILE="${CODERUNNER_PROFILE:-auto}"
# What this run was given (an option or its CODERUNNER_* variable). The rest is kept from an existing sandbox.
CPUS_GIVEN="${CODERUNNER_CPUS:+1}"
MOUNTS_GIVEN=""
SEARCH="${CODERUNNER_SEARCH:-0}"
MOUNT_SPECS=()
VOLUME_ARGS=()
NETWORK_MODE="${CODERUNNER_NETWORK:-default}"
IMAGE="${CODERUNNER_IMAGE:-}"
BUILD_IMAGE=0
# Published sandbox images for this checkout (see .github/workflows/docker-build.yml). Until a tag is
# published, the installer builds the image from the checkout instead.
SANDBOX_TAG="0.2.0"
ASSISTANT=1
MODEL=""
RUNTIME=""
TERMINAL_SETUP=0
OPEN_APP=1
REPLACE_SANDBOX=0

usage() {
    cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --cpus N                  CPU count (default: 4)
  --memory SIZE             Memory limit, e.g. 2g or 8192m (default: 2g lite, 4g full)
  --profile lite|full       lite: code runs as plain processes, no Jupyter or browser in the
                            sandbox (the assistant uses your own browser), about 1 GB.
                            full: Jupyter kernels and a headless browser for MCP clients.
                            Default: lite with the assistant, full with --no-assistant
  --mount HOST:TARGET[:ro|rw]
                            Mount a host directory under /workspace.
                            Mounts are read-only unless :rw is specified.
  --network MODE            default (internet), none (no network) or proxy
                            (only owner-approved hosts; macOS). Default: default
  --build                   Build the sandbox image from this checkout
  --image NAME              Use a specific sandbox image
  --model ID                Use this model instead of the hardware-based pick (sets it up in this terminal)
  --runtime ollama          Serve models with Ollama instead of CodeRunner's own llama.cpp
  --terminal-setup          Download and set up the model in this terminal instead of in the app.
                            The default on a desktop is the app; over SSH or without a display it is the terminal
  --no-open                 Do not open the app at the end (it prints the command to open it)
  --no-assistant            Install the sandbox and the coderunner CLI only (no model setup or login service)
  --desktop                 Bake the assistant's desktop (Xfce, VNC, Chrome) into a built image even with --no-assistant
  --replace-sandbox         Replace an existing sandbox whose settings differ without asking (its uploads,
                            browser profile, Downloads and /workspace are copied out first)
  --search                  Search mode: the file index and the search tools for Claude Code, Codex and other
                            agents over MCP. No sandbox VM, no chat model (about 1.5 GB, a few minutes).
  -y, --yes                 Accepted for older scripts: the installer no longer asks before fetching a model runtime
  -h, --help                Show this help
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --cpus)
            [ "$#" -ge 2 ] || { echo "Error: --cpus requires a value." >&2; exit 2; }
            CPUS="$2"
            CPUS_GIVEN=1
            shift 2
            ;;
        --memory)
            [ "$#" -ge 2 ] || { echo "Error: --memory requires a value." >&2; exit 2; }
            MEMORY="$2"
            shift 2
            ;;
        --mount)
            [ "$#" -ge 2 ] || { echo "Error: --mount requires a value." >&2; exit 2; }
            MOUNT_SPECS+=("$2")
            MOUNTS_GIVEN=1
            shift 2
            ;;
        --network)
            [ "$#" -ge 2 ] || { echo "Error: --network requires a value." >&2; exit 2; }
            NETWORK_MODE="$2"
            shift 2
            ;;
        --image)
            [ "$#" -ge 2 ] || { echo "Error: --image requires a value." >&2; exit 2; }
            IMAGE="$2"
            shift 2
            ;;
        --model)
            [ "$#" -ge 2 ] || { echo "Error: --model requires a value." >&2; exit 2; }
            MODEL="$2"
            shift 2
            ;;
        --runtime)
            [ "$#" -ge 2 ] || { echo "Error: --runtime requires a value." >&2; exit 2; }
            RUNTIME="$2"
            shift 2
            ;;
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --build)
            BUILD_IMAGE=1
            shift
            ;;
        --search)
            SEARCH=1
            shift
            ;;
        --terminal-setup)
            TERMINAL_SETUP=1
            shift
            ;;
        --no-open)
            OPEN_APP=0
            shift
            ;;
        --no-assistant)
            ASSISTANT=0
            shift
            ;;
        --desktop)
            DESKTOP_IMAGE=1
            shift
            ;;
        --replace-sandbox)
            REPLACE_SANDBOX=1
            shift
            ;;
        -y|--yes)
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'." >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! [[ "$CPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: CPU count must be a positive integer." >&2
    exit 2
fi
PROFILE_GIVEN=""
MEMORY_GIVEN=""
[ "$PROFILE" = "auto" ] || PROFILE_GIVEN=1
[ -z "$MEMORY" ] || MEMORY_GIVEN=1
if [ "$PROFILE" = "auto" ]; then
    if [ "$ASSISTANT" = "1" ]; then PROFILE=lite; else PROFILE=full; fi
fi
if [ "$PROFILE" != "lite" ] && [ "$PROFILE" != "full" ]; then
    echo "Error: --profile must be lite or full." >&2
    exit 2
fi
if [ -z "$MEMORY" ]; then
    # lite: the assistant's general Linux VM (a shell first); 2 GB leaves room for builds and small servers.
    if [ "$PROFILE" = "lite" ]; then MEMORY=2g; else MEMORY=4g; fi
fi
if ! [[ "$MEMORY" =~ ^[1-9][0-9]*([KkMmGgTtPp][Bb]?)?$ ]]; then
    echo "Error: memory must be a positive size such as 4g or 8192m." >&2
    exit 2
fi
MEMORY=$(printf '%s' "$MEMORY" | tr '[:upper:]' '[:lower:]')
MEMORY=${MEMORY%b}

NORMALIZED_MOUNTS=()
for spec in ${MOUNT_SPECS[@]+"${MOUNT_SPECS[@]}"}; do
    source_path=${spec%%:*}
    remainder=${spec#*:}
    if [ "$remainder" = "$spec" ] || [ -z "$source_path" ] || [ -z "$remainder" ]; then
        echo "Error: mount must use HOST:TARGET[:ro|rw]." >&2
        exit 2
    fi
    target_path=${remainder%%:*}
    if [ "$target_path" = "$remainder" ]; then
        mode="ro"
    else
        mode=${remainder#*:}
        if [[ "$mode" == *:* ]]; then
            echo "Error: mount must use HOST:TARGET[:ro|rw]." >&2
            exit 2
        fi
    fi
    if [ "$mode" != "ro" ] && [ "$mode" != "rw" ]; then
        echo "Error: mount mode must be 'ro' or 'rw'." >&2
        exit 2
    fi
    if [ ! -d "$source_path" ]; then
        echo "Error: mount source is not a directory: $source_path" >&2
        exit 2
    fi
    source_path=$(cd "$source_path" && pwd -P)
    # Never hand the sandbox the host's tokens, secrets or assistant state.
    mkdir -p "$CODERUNNER_HOME"
    state_path=$(cd "$CODERUNNER_HOME" && pwd -P)
    if [ "$source_path" = "$state_path" ] || [[ "$state_path" == "$source_path"/* ]] \
        || [[ "$source_path" == "$state_path"/* ]] || [ "$source_path" = "/" ]; then
        echo "Error: mount source must not contain or be inside $CODERUNNER_HOME (tokens and secrets)." >&2
        exit 2
    fi
    case "$target_path" in
        /workspace|/workspace/*) ;;
        *)
            echo "Error: mount targets must be /workspace or a path below it." >&2
            exit 2
            ;;
    esac
    if [[ "$target_path" == *"/../"* ]] || [[ "$target_path" == */.. ]] || [[ "$target_path" == *"//"* ]]; then
        echo "Error: mount target contains an invalid path segment." >&2
        exit 2
    fi
    for existing in ${NORMALIZED_MOUNTS[@]+"${NORMALIZED_MOUNTS[@]}"}; do
        existing_target=${existing#*:}
        existing_target=${existing_target%:*}
        if [ "$existing_target" = "$target_path" ]; then
            echo "Error: duplicate mount target: $target_path" >&2
            exit 2
        fi
    done
    NORMALIZED_MOUNTS+=("$source_path:$target_path:$mode")
    if [ "$mode" = "ro" ]; then
        VOLUME_ARGS+=(--volume "$source_path:$target_path:ro")
    else
        # Apple's --volume syntax represents writable mounts by omitting :ro.
        VOLUME_ARGS+=(--volume "$source_path:$target_path")
    fi
done

case "$NETWORK_MODE" in
    default|none|proxy) ;;
    *)
        echo "Error: --network must be 'default', 'none' or 'proxy'." >&2
        exit 2
        ;;
esac

# The sandbox credential is created once and shared with host tools through a
# 0600 file. An exported CODERUNNER_API_TOKEN takes precedence and is saved.
ensure_token() {
    local token_file="$CODERUNNER_HOME/api-token" token
    mkdir -p "$CODERUNNER_HOME"
    if [ -n "${CODERUNNER_API_TOKEN:-}" ]; then
        token="$CODERUNNER_API_TOKEN"
    elif [ -s "$token_file" ]; then
        token=$(tr -d '[:space:]' < "$token_file")
    else
        token=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))' 2>/dev/null \
            || openssl rand -base64 48 | tr '+/' '-_' | tr -d '=\n')
    fi
    if [ "${#token}" -lt 32 ] || [[ "$token" =~ [[:space:]] ]]; then
        echo "❌ CODERUNNER_API_TOKEN must be at least 32 characters without whitespace." >&2
        exit 1
    fi
    (umask 077 && printf '%s\n' "$token" > "$token_file")
    CODERUNNER_API_TOKEN="$token"
    export CODERUNNER_API_TOKEN
}
ensure_token

echo "→ Ensuring coderunner assets directories…"
ASSETS_SRC="$CODERUNNER_HOME/assets"
mkdir -p "$ASSETS_SRC/skills/user"
mkdir -p "$ASSETS_SRC/outputs"

MCP_HOST="127.0.0.1"

# Wait until the MCP server inside the container answers over HTTP.
wait_for_server() {
    echo "Waiting for the MCP server to become ready (this can take a minute)..."
    local code auth_code unauth_code
    for _ in $(seq 1 60); do
        code=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 2 "http://$MCP_HOST:8222/health" 2>/dev/null)
        if [ "$code" = "200" ]; then
            unauth_code=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 2 \
                "http://$MCP_HOST:8222/v1/sessions/session")
            auth_code=$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 2 \
                -H @<(printf 'Authorization: Bearer %s\n' "$CODERUNNER_API_TOKEN") \
                "http://$MCP_HOST:8222/v1/sessions/session")
            if [ "$auth_code" != "200" ] || [ "$unauth_code" != "401" ]; then
                echo "❌ The server must reject anonymous requests and accept the configured credential."
                echo "   Published images built before authentication ignore the token. Recreate the sandbox"
                echo "   from this checkout: container delete coderunner && ./install.sh --build"
                return 1
            fi
            echo "✅ Sandbox ready. MCP server: http://$MCP_HOST:8222/mcp (token: coderunner token)"
            return 0
        fi
        sleep 2
    done
    echo "❌ The container started but the MCP server did not respond within 120 seconds."
    echo "   Check the container logs with: container logs coderunner (or docker logs coderunner)"
    echo "   If coderunner.local does not resolve, verify domain = \"local\" in ~/.config/container/config.toml"
    echo "   and check the DNS service with: container system dns list"
    return 1
}

# Values the sandbox uses to reach the host gateway (local model, secret
# injection) and, in proxy mode, the egress proxy. Call this only inside the
# subshell that starts the container: the values are exported there and passed
# by name so the credential never appears in a process list, and the proxy
# settings never leak into this installer's own pip/brew/model downloads.
export_gateway_env() {
    local gateway="$1"
    export CODERUNNER_GATEWAY_URL="http://$gateway:8223"
    export OPENAI_BASE_URL="$CODERUNNER_GATEWAY_URL/v1"
    export OPENAI_API_KEY="$CODERUNNER_API_TOKEN"
    GATEWAY_ENV_ARGS=(--env CODERUNNER_GATEWAY_URL --env OPENAI_BASE_URL --env OPENAI_API_KEY)
    if [ "$NETWORK_MODE" = "proxy" ]; then
        local proxy="http://coderunner:$CODERUNNER_API_TOKEN@$gateway:8225"
        export HTTP_PROXY="$proxy" HTTPS_PROXY="$proxy" http_proxy="$proxy" https_proxy="$proxy"
        export NO_PROXY="localhost,127.0.0.1,$gateway" no_proxy="localhost,127.0.0.1,$gateway"
        GATEWAY_ENV_ARGS+=(--env HTTP_PROXY --env HTTPS_PROXY --env http_proxy --env https_proxy
                           --env NO_PROXY --env no_proxy)
    fi
}

# Settings not given on this run are the existing sandbox's (one a line: cpus=, memory=, profile=, mount=), so a
# rerun such as `git pull && ./install.sh` keeps what it has and only what was asked can differ.
keep_unasked_settings() {
    local value line
    value=$(printf '%s\n' "$1" | sed -n 's/^cpus=//p')
    [ -n "$CPUS_GIVEN" ] || [ -z "$value" ] || CPUS="$value"
    value=$(printf '%s\n' "$1" | sed -n 's/^memory=//p')
    [ -n "$MEMORY_GIVEN" ] || [ -z "$value" ] || MEMORY="$value"
    value=$(printf '%s\n' "$1" | sed -n 's/^profile=//p')
    [ -n "$PROFILE_GIVEN" ] || [ -z "$value" ] || PROFILE="$value"
    [ -z "$MOUNTS_GIVEN" ] || return 0
    NORMALIZED_MOUNTS=()
    VOLUME_ARGS=()
    while IFS= read -r line; do
        value=${line#mount=}
        case "$line" in
            mount=*:ro) NORMALIZED_MOUNTS+=("$value"); VOLUME_ARGS+=(--volume "$value") ;;
            mount=*:rw) NORMALIZED_MOUNTS+=("$value"); VOLUME_ARGS+=(--volume "${value%:rw}") ;;   # Apple: no :rw
        esac
    done <<< "$1"
}

desired_config() {
    local config="cpus=$CPUS"$'\n'"memory=$MEMORY"$'\n'"profile=$PROFILE"
    if [ -n "${NORMALIZED_MOUNTS[*]-}" ]; then
        local sorted_mounts
        sorted_mounts=$(printf '%s\n' ${NORMALIZED_MOUNTS[@]+"${NORMALIZED_MOUNTS[@]}"} | LC_ALL=C sort)
        config="${config}"$'\n'"$(printf '%s\n' "$sorted_mounts" | sed 's/^/mount=/')"
    fi
    printf '%s' "$config"
}

# The builder VM kept ~13 GB of disk and 2 GB of memory after building the image; on an 18 GB Mac with a
# full disk the build itself failed while loading the result. With 20 GB free the lite build also ran out of
# space while saving the exported image ("No space left on device" after "sending tarball"); 26 GB has room.
BUILD_SPACE_GB=26

# Docker on Linux: the image (6.4 GB) and its build cache (about 7 GB) went to the system disk, which a 12 GB
# model download then filled to 0 bytes.
DOCKER_BUILD_SPACE_GB=16

check_build_space() {       # check_build_space [folder on the disk the build writes to] [GB it needs]
    local free_gb need="${2:-$BUILD_SPACE_GB}"
    free_gb=$(df -Pk "${1:-$SCRIPT_DIR}" 2>/dev/null | awk 'NR == 2 {print int($4 / 1048576)}')
    if [ -n "$free_gb" ] && [ "$free_gb" -lt "$need" ]; then
        echo "❌ Building the sandbox image needs about $need GB free on the disk with ${1:-$SCRIPT_DIR}; $free_gb GB is free."
        exit 1
    fi
}

# Builds the sandbox image with Docker, once more after a failure: one package download that timed out stopped
# the whole install with what read like a broken dependency.
docker_build_image() {
    local root attempt
    root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)
    check_build_space "${root:-/}" "$DOCKER_BUILD_SPACE_GB"
    echo "Building the sandbox image $IMAGE from $SCRIPT_DIR. This takes 10 to 30 minutes."
    for attempt in 1 2; do
        # shellcheck disable=SC2046  # build_args prints one argument a line: split on purpose
        if docker build $(build_args) -t "$IMAGE" "$SCRIPT_DIR"; then
            docker image prune -f >/dev/null 2>&1 || true      # dangling layers from earlier builds; tagged images stay
            return 0
        fi
        [ "$attempt" = 2 ] || echo "The build stopped, usually because a download timed out. Trying once more..."
    done
    echo "❌ The sandbox image could not be built. This is usually the network: run ./install.sh again."
    exit 1
}

remove_builder() {
    container builder stop >/dev/null 2>&1 || true
    container builder delete >/dev/null 2>&1 || true
}

# The base images the Dockerfile pulls by digest (its FROM lines), which a build leaves behind untagged.
base_image_digests() {
    sed -n 's/^FROM[[:space:]][[:space:]]*[^[:space:]]*@\(sha256:[0-9a-f]\{64\}\).*/\1/p' "$SCRIPT_DIR/Dockerfile"
}

# After a build: the builder VM, dangling images and the untagged base images go (about 2 GB on the Mac; the next
# build pulls the bases again). A tagged image, the one just built included, is never removed.
remove_build_leftovers() {
    local digest name
    remove_builder
    container image prune >/dev/null 2>&1 || true
    for digest in $(base_image_digests); do
        while read -r name; do
            case "$name" in
                "$IMAGE") ;;
                *"@$digest") container image delete "$name" >/dev/null 2>&1 || true ;;
            esac
        done < <(container image list -q 2>/dev/null)
    done
}

# The assistant's sandbox comes with its desktop (Xfce, a VNC screen and Chrome) baked into a locally built image,
# so a re-created VM has it at once; the daemon installs it into a VM without one by itself.
build_args() {
    if [ "$ASSISTANT" = "1" ] || [ "${DESKTOP_IMAGE:-0}" = "1" ]; then printf '%s\n' --build-arg DESKTOP=1; fi
}

# The data volume outlives the VM: the desktop Chrome's sign-ins, its Downloads and /workspace are kept there
# (entrypoint.sh links them), so an image upgrade that creates the VM again loses none of them. Removing the VM
# (`container delete`, `coderunner sandbox reset`) leaves the volume.
DATA_VOLUME="coderunner-data"

# What differs between two sets of settings, one a line (cpus=, memory=, profile=, network=, image=, mount=).
describe_difference() {     # describe_difference <the sandbox's> <asked>
    local key was want out=""
    for key in cpus memory profile network image mount; do
        was=$(printf '%s\n' "$1" | sed -n "s/^$key=//p" | tr '\n' ' ')
        want=$(printf '%s\n' "$2" | sed -n "s/^$key=//p" | tr '\n' ' ')
        [ "$was" = "$want" ] && continue
        [ "$key" = mount ] && key=mounts
        out="$out; $key ${was% }, asked ${want% }"
    done
    printf '%s' "${out#; }"
}

# What a sandbox keeps only on its own disk, in a tar on stdout, run inside it: /app/uploads (where code ran and
# wrote its files, without the host folders mounted there, the image's skills and the kernel's id), the desktop
# Chrome's profile and Downloads, and /workspace unless a host folder is mounted there. What links into the data
# volume outlives the VM and is left out, as are host folders below these paths (--one-file-system).
IFS= read -r -d '' GUEST_FILES <<'SH' || true
cd / || exit 1
home="$(getent passwd "${CODERUNNER_DESKTOP_USER:-box}" 2>/dev/null | cut -d: -f6)"; home="${home#/}"
set --
for p in app/uploads/* app/uploads/.[!.]*; do
    case "$p" in app/uploads/skills|app/uploads/outputs|app/uploads/python_kernel_id.txt) continue ;; esac
    [ -e "$p" ] && [ ! -L "$p" ] && set -- "$@" "$p"
done
for p in "$home/.config/coderunner-chrome" "$home/Downloads"; do
    [ -n "$home" ] && [ -d "$p" ] && [ ! -L "$p" ] && set -- "$@" "$p"
done
if [ -d workspace ] && [ ! -L workspace ] && ! awk '$2 == "/workspace" {f=1} END {exit !f}' /proc/mounts 2>/dev/null; then
    set -- "$@" workspace
fi
[ $# -eq 0 ] && exit 0
exec tar -cf - --one-file-system --exclude='*/Cache' --exclude='*/Code Cache' --exclude='*/GPUCache' \
    --exclude='*/Singleton*' "$@"
SH

# The sandbox cannot be kept for what was asked: with the owner's agreement (asked at a terminal, or
# --replace-sandbox), what it keeps only on its own disk is copied to the host, then it is deleted, so the caller
# creates it again. Nothing is deleted without that copy. Host folders, the assets and the data volume are outside
# it and stay as they are; packages installed in it and files in other folders go with it, which is why it asks.
replace_sandbox() {         # replace_sandbox container|docker <why>
    local tool="$1" copy answer
    copy="$CODERUNNER_HOME/sandbox-files-$(date +%Y%m%d-%H%M%S).tar"
    echo "The existing sandbox has to be replaced: $2."
    echo "Its uploads, browser profile, Downloads and /workspace are copied to $copy first (or kept on the data volume)."
    echo "Anything else inside it (packages installed there, files in other folders) is not kept."
    if [ "$REPLACE_SANDBOX" != "1" ]; then
        if [ -t 0 ] && [ -t 1 ]; then
            read -r -p "Replace it now? [y/N] " answer || answer=""
            case "$answer" in
                y|Y|yes|Yes|YES) ;;
                *) echo "Nothing was changed."; return 1 ;;
            esac
        else
            echo "Nothing was changed. To go ahead, run ./install.sh again with the same options and --replace-sandbox."
            return 1
        fi
    fi
    echo "Copying them out ..."
    "$tool" start coderunner >/dev/null 2>&1 || true     # its files are read through exec, which needs it running
    if ! "$tool" exec -i coderunner sh -c "$GUEST_FILES" < /dev/null > "$copy"; then
        rm -f "$copy"
        echo "❌ Those folders could not be copied out, so nothing was deleted. Check it with: $tool logs coderunner"
        echo "   Then run ./install.sh again with the same options."
        return 1
    fi
    "$tool" stop coderunner >/dev/null 2>&1 || true
    if [ "$tool" = docker ]; then docker rm --force coderunner >/dev/null; else container delete --force coderunner >/dev/null; fi \
        || { echo "❌ The old sandbox could not be deleted. The copy is in $copy"; return 1; }
    if [ -s "$copy" ]; then
        echo "Deleted it. The copy is in $copy (list it with: tar -tvf $copy)."
    else
        rm -f "$copy"
        echo "Deleted it; those folders held nothing outside the data volume."
    fi
}

# ---------------------------------------------------------------- macOS ----

install_sandbox_macos() {
    macos_version=$(sw_vers -productVersion | awk -F. '{print $1 "." $2}')
    macos_major=${macos_version%%.*}
    if [ "$macos_major" -lt 26 ]; then
        echo "Warning: Your macOS version is $macos_version. Version 26.0 or later is recommended. Some features of 'container' might not work properly."
    else
        echo "✅ macOS system detected."
    fi

    if command -v container &> /dev/null; then
        echo "Apple 'container' tool detected. Current version:"
        container --version
        current_version=$(container --version | awk '{print $4}')
        # A newer 'container' is kept: replacing it with the tested version would be a downgrade, with sudo.
        if ! version_at_least "$current_version" "$CONTAINER_VERSION"; then
            echo "Updating Apple 'container' to version $CONTAINER_VERSION..."
            install_container_tool
        fi
    else
        echo "Apple 'container' tool not detected. Proceeding with installation..."
        install_container_tool
    fi

    # Restart the container system to clean up stale connections.
    echo "Stopping any existing container system..."
    container system stop 2>/dev/null || true
    sleep 2
    echo "Starting the Sandbox Container system (this may take a few minutes if downloading kernel)..."
    if ! container system start; then
        echo "❌ Failed to start container system."
        exit 1
    fi
    if container system status &>/dev/null; then
        echo "✅ Container system is ready."
    else
        echo "❌ Container system started but status check failed."
        echo "Try running: container system stop && container system start"
        exit 1
    fi

    echo "Setting up local network domain..."
    echo "Running: sudo container system dns create local"
    sudo container system dns create local 2>/dev/null || echo "DNS domain 'local' already exists (this is fine)"

    # Since container 1.0, the default DNS domain is set in the service config
    # file instead of `container system property set dns.domain`.
    CONTAINER_CONFIG="$HOME/.config/container/config.toml"
    mkdir -p "$(dirname "$CONTAINER_CONFIG")"
    touch "$CONTAINER_CONFIG"
    dns_changed=$(python3 - "$CONTAINER_CONFIG" <<'PY'
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
text = path.read_text()
match = re.search(r"(?ms)^\[dns\]\s*\n(.*?)(?=^\[|\Z)", text)
changed = not (
    match and re.search(r'(?m)^domain\s*=\s*"local"\s*$', match.group(1))
)
if not changed:
    print(0)
    raise SystemExit
if match:
    body = match.group(1)
    if re.search(r"(?m)^domain\s*=", body):
        body = re.sub(r'(?m)^domain\s*=.*$', 'domain = "local"', body)
    else:
        body = 'domain = "local"\n' + body
    text = text[:match.start(1)] + body + text[match.end(1):]
else:
    text = text.rstrip() + '\n\n[dns]\ndomain = "local"\n'
path.write_text(text)
print(1)
PY
)
    if [ "$dns_changed" = "1" ]; then
        echo "Configured DNS domain 'local' in $CONTAINER_CONFIG; restarting container system..."
        container system stop 2>/dev/null || true
        if ! container system start; then
            echo "❌ Failed to restart container system after DNS configuration."
            exit 1
        fi
    fi

    NETWORK_ARGS=()
    MCP_HOST="coderunner.local"
    case "$NETWORK_MODE" in
        default)
            EXPECTED_NETWORK="default"
            ;;
        none|proxy)
            # Host-only network. In proxy mode the only way out is the host's egress proxy.
            EXPECTED_NETWORK=$([ "$NETWORK_MODE" = "none" ] && echo "coderunner-offline" || echo "coderunner-egress")
            if ! container network inspect "$EXPECTED_NETWORK" &>/dev/null; then
                container network create --internal "$EXPECTED_NETWORK"
            fi
            NETWORK_ARGS=(--network "$EXPECTED_NETWORK" --publish 127.0.0.1:8222:8222)
            MCP_HOST="127.0.0.1"
            ;;
    esac
    gateway=$(container network inspect "$EXPECTED_NETWORK" 2>/dev/null | python3 -c '
import ipaddress, json, sys

def find(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if "gateway" in key.lower() and isinstance(value, str):
                try:
                    return str(ipaddress.ip_address(value.split("/")[0]))
                except ValueError:
                    pass
        for value in node.values():
            found = find(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find(value)
            if found:
                return found
    return None

try:
    print(find(json.load(sys.stdin)) or "")
except Exception:
    print("")
')
    gateway=${gateway:-192.168.64.1}

    CONFIG_FILE="$CODERUNNER_HOME/container-config"
    config_now=$(desired_config)
    if container inspect coderunner &>/dev/null; then
        local saved why="" existing_network
        # An installer without profiles saved no profile line, and one from before configurable resources and
        # mounts saved nothing (8 CPUs, 4 GB). Their sandbox ran Jupyter and a browser: the full profile.
        if [ -f "$CONFIG_FILE" ]; then saved=$(cat "$CONFIG_FILE"); else saved=$'cpus=8\nmemory=4g'; fi
        if ! printf '%s\n' "$saved" | grep -q '^profile='; then
            saved=$(printf '%s\n' "$saved" | awk '{print} /^memory=/ {print "profile=full"}')
            # Its image predates the shell, terminal and desktop the assistant uses, and it has no data volume. Its
            # replacement is a new sandbox for the assistant: this installer's defaults for what was not given.
            [ "$ASSISTANT" = "1" ] && why="it was made by an installer without profiles, and the assistant needs a newer image"
        fi
        if [ -z "$why" ]; then
            keep_unasked_settings "$saved"
            config_now=$(desired_config)
        fi
        existing_network=$(container inspect coderunner | python3 -c '
import json, sys
networks = json.load(sys.stdin)[0]["configuration"]["networks"]
print(networks[0]["network"] if networks else "default")
')
        if [ -z "$why" ] && [ "$saved" != "$config_now" ]; then
            why="its settings differ ($(describe_difference "$saved" "$config_now"))"
        elif [ -z "$why" ] && [ "$existing_network" != "$EXPECTED_NETWORK" ]; then
            why="it uses network '$existing_network', but '$EXPECTED_NETWORK' was requested"
        fi
        if [ -n "$why" ]; then
            replace_sandbox container "$why" || exit 1
        elif [ "$(cat "$CONFIG_FILE" 2>/dev/null)" != "$config_now" ]; then
            printf '%s' "$config_now" > "$CONFIG_FILE"       # the same settings, saved in this installer's form
        fi
    fi

    echo "Stopping any existing coderunner container..."
    container stop coderunner 2>/dev/null || true
    sleep 2

    echo "Trying to resume any existing coderunner container..."
    if container inspect coderunner &>/dev/null; then
        if container start coderunner; then
            wait_for_server || exit 1
            return 0
        fi
        echo "❌ The existing sandbox could not be started. Check its logs with: container logs coderunner"
        echo "   Then run ./install.sh again. Deleting it would lose the files it keeps only inside itself."
        exit 1
    fi

    if [ "$BUILD_IMAGE" = "1" ]; then
        IMAGE="${IMAGE:-coderunner-local:latest}"
        check_build_space
        echo "Building the sandbox image $IMAGE from $SCRIPT_DIR (this takes a while)..."
        # After an install or upgrade the builder image is downloaded on first use; inside
        # `container build` that download can outlast the API timeout, so start the builder first.
        container builder start >/dev/null 2>&1 || true
        # shellcheck disable=SC2046  # build_args prints one argument a line: split on purpose
        if ! container build $(build_args) -t "$IMAGE" "$SCRIPT_DIR"; then
            remove_builder
            echo "❌ Image build failed."
            exit 1
        fi
        remove_build_leftovers
    else
        IMAGE="${IMAGE:-instavm/coderunner:$SANDBOX_TAG}"
        if container image inspect "$IMAGE" &>/dev/null; then
            echo "Using the image already on this Mac: $IMAGE"
        elif echo "Pulling the image: $IMAGE" && ! container image pull "$IMAGE"; then
            if [ "$IMAGE" != "instavm/coderunner:$SANDBOX_TAG" ] || [ ! -f "$SCRIPT_DIR/Dockerfile" ]; then
                echo "❌ Failed to pull image. Please check your internet connection and try again."
                exit 1
            fi
            echo "The $SANDBOX_TAG sandbox image is not published yet; building it from this checkout instead."
            IMAGE="coderunner-local:latest"
            check_build_space
            container builder start >/dev/null 2>&1 || true
            # shellcheck disable=SC2046  # build_args prints one argument a line: split on purpose
            container build $(build_args) -t "$IMAGE" "$SCRIPT_DIR" || { remove_builder; echo "❌ Image build failed."; exit 1; }
            remove_build_leftovers
        fi
    fi

    echo "Starting coderunner ($PROFILE profile) with $CPUS CPUs and $MEMORY memory..."
    container volume inspect "$DATA_VOLUME" &>/dev/null || container volume create "$DATA_VOLUME" >/dev/null \
        || echo "Warning: could not create the data volume $DATA_VOLUME; the VM's own disk keeps everything."
    DATA_ARGS=()
    if container volume inspect "$DATA_VOLUME" &>/dev/null; then DATA_ARGS=(--volume "$DATA_VOLUME:/data"); fi
    if (export_gateway_env "$gateway" && container run \
      --volume "$ASSETS_SRC/skills/user:/app/uploads/skills/user" \
      ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} \
      --volume "$ASSETS_SRC/outputs:/app/uploads/outputs" \
      ${VOLUME_ARGS[@]+"${VOLUME_ARGS[@]}"} \
      --name coderunner \
      --detach \
      --cpus "$CPUS" \
      --memory "$MEMORY" \
      --env CODERUNNER_API_TOKEN \
      --env CODERUNNER_PROFILE="$PROFILE" \
      "${GATEWAY_ENV_ARGS[@]}" \
      ${NETWORK_ARGS[@]+"${NETWORK_ARGS[@]}"} \
      "$IMAGE"); then
        printf '%s' "$config_now" > "$CONFIG_FILE"
        wait_for_server || exit 1
    else
        echo "❌ Failed to start coderunner container. Please check the logs with: container logs coderunner"
        exit 1
    fi
}

# ---------------------------------------------------------------- Linux ----

# Bytes in a size such as 2g or 8192m, as Docker counts them (powers of 1024).
memory_bytes() {
    local size="$1" unit=1
    case "$size" in
        *k) unit=1024 ;;
        *m) unit=$((1024 * 1024)) ;;
        *g) unit=$((1024 * 1024 * 1024)) ;;
        *t) unit=$((1024 * 1024 * 1024 * 1024)) ;;
        *p) unit=$((1024 * 1024 * 1024 * 1024 * 1024)) ;;
    esac
    echo $(( ${size%[kmgtp]} * unit ))
}

# The settings the installer gives a container, one a line as describe_difference reads them. The image is compared
# only when one is asked for by name or built: otherwise any image this installer chose is fine.
docker_settings_text() {    # docker_settings_text CPUS BYTES PROFILE NETWORK IMAGE [MOUNT...]
    local memory="$2"
    if [ $((memory % 1073741824)) = 0 ]; then memory="$((memory / 1073741824))g"
    elif [ $((memory % 1048576)) = 0 ]; then memory="$((memory / 1048576))m"; fi
    printf 'cpus=%s\nmemory=%s\nprofile=%s\nnetwork=%s\n' "$1" "$memory" "$3" "$4"
    [ -z "$5" ] || printf 'image=%s\n' "$5"
    shift 5
    [ "$#" = 0 ] || printf 'mount=%s\n' "$@" | LC_ALL=C sort
}

wanted_image() {
    if [ -n "$IMAGE" ]; then echo "$IMAGE"; elif [ "$BUILD_IMAGE" = "1" ]; then echo "coderunner-local:latest"; fi
}

docker_settings_wanted() {
    docker_settings_text "$CPUS" "$(memory_bytes "$MEMORY")" "$PROFILE" default "$(wanted_image)" \
        ${NORMALIZED_MOUNTS[@]+"${NORMALIZED_MOUNTS[@]}"}
}

# The existing container's settings, from docker inspect. A container without CODERUNNER_PROFILE runs the full one.
DOCKER_SETTINGS='nanocpus={{.HostConfig.NanoCpus}}
memory={{.HostConfig.Memory}}
network={{.HostConfig.NetworkMode}}
image={{.Config.Image}}
{{range .Config.Env}}env={{.}}
{{end}}{{range .Mounts}}mount={{.Source}}:{{.Destination}}:{{if .RW}}rw{{else}}ro{{end}}
{{end}}'
docker_settings() {
    local inspected line nanocpus=0 memory=0 network=default image="" profile=full mounts=()
    inspected=$(docker inspect --format "$DOCKER_SETTINGS" coderunner) || return 1
    while IFS= read -r line; do
        case "$line" in
            nanocpus=*) nanocpus=${line#nanocpus=} ;;
            memory=*) memory=${line#memory=} ;;
            network=bridge) ;;
            network=*) network=${line#network=} ;;
            image=*) image=${line#image=} ;;
            env=CODERUNNER_PROFILE=*) profile=${line#env=CODERUNNER_PROFILE=} ;;
            mount=*:/workspace:r[ow]|mount=*:/workspace/*) mounts+=("${line#mount=}") ;;
        esac
    done <<< "$inspected"
    [ -n "$(wanted_image)" ] || image=""
    docker_settings_text "$((nanocpus / 1000000000))" "$memory" "$profile" "$network" "$image" \
        ${mounts[@]+"${mounts[@]}"}
}

install_sandbox_linux() {
    if grep -qi microsoft /proc/version 2>/dev/null; then
        echo "✅ WSL2 detected; using Docker inside WSL."
    fi
    if ! command -v docker &> /dev/null; then
        echo "❌ Docker is required: https://docs.docker.com/engine/install/ (or Docker Desktop with WSL integration)."
        exit 1
    fi
    if ! docker info &> /dev/null; then
        echo "❌ Cannot reach the Docker daemon. Start it, or add your user to the docker group."
        exit 1
    fi
    if [ "$NETWORK_MODE" != "default" ]; then
        echo "❌ --network $NETWORK_MODE currently needs Apple container on macOS. Use the default mode on Linux."
        exit 2
    fi
    if docker info --format '{{.OperatingSystem}}' 2>/dev/null | grep -qi "docker desktop" \
        && [ "${CODERUNNER_ALLOW_DOCKER_DESKTOP:-0}" != "1" ]; then
        echo "❌ Docker Desktop lets containers reach every service listening on this computer's loopback"
        echo "   (model runtimes, signal-cli, development servers) through host.docker.internal."
        echo "   Use Docker Engine, or accept the risk with CODERUNNER_ALLOW_DOCKER_DESKTOP=1 ./install.sh"
        exit 1
    fi
    local nproc_count
    nproc_count=$(nproc 2>/dev/null || echo "$CPUS")
    if [ "$CPUS" -gt "$nproc_count" ]; then
        CPUS="$nproc_count"
    fi
    RUNTIME_ARGS=()
    runtime="${CODERUNNER_DOCKER_RUNTIME:-}"
    if [ -z "$runtime" ] && docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"runsc"'; then
        runtime="runsc"
    fi
    if [ -n "$runtime" ]; then
        echo "Using the $runtime container runtime."
        RUNTIME_ARGS=(--runtime "$runtime")
    fi
    MCP_HOST="127.0.0.1"

    if docker inspect coderunner &> /dev/null; then
        local have want
        if ! have=$(docker_settings); then
            echo "❌ The existing sandbox's settings could not be read: docker inspect coderunner"
            exit 1
        fi
        keep_unasked_settings "$have"
        want=$(docker_settings_wanted)
        if [ "$have" = "$want" ]; then
            echo "Resuming the existing coderunner container..."
            if docker start coderunner > /dev/null; then
                wait_for_server || exit 1
                return 0
            fi
            echo "❌ The existing sandbox could not be started. Check its logs with: docker logs coderunner"
            echo "   Then run ./install.sh again. Deleting it would lose the files it keeps only inside itself."
            exit 1
        fi
        replace_sandbox docker "its settings differ ($(describe_difference "$have" "$want"))" || exit 1
    fi

    if [ "$BUILD_IMAGE" = "1" ]; then
        IMAGE="${IMAGE:-coderunner-local:latest}"
        docker_build_image
    elif [ -n "$IMAGE" ] && docker image inspect "$IMAGE" &> /dev/null; then
        echo "Using the image $IMAGE already on this computer."     # --image coderunner-local:latest, say
    else
        IMAGE="${IMAGE:-instavm/coderunner:$SANDBOX_TAG}"
        if ! docker pull "$IMAGE"; then
            if [ "$IMAGE" != "instavm/coderunner:$SANDBOX_TAG" ] || [ ! -f "$SCRIPT_DIR/Dockerfile" ]; then
                echo "❌ Failed to pull $IMAGE."
                exit 1
            fi
            echo "The $SANDBOX_TAG sandbox image could not be downloaded (above), so it is built from this checkout."
            IMAGE="coderunner-local:latest"
            docker_build_image
        fi
    fi
    DOCKER_VOLUMES=()
    for spec in ${NORMALIZED_MOUNTS[@]+"${NORMALIZED_MOUNTS[@]}"}; do
        DOCKER_VOLUMES+=(--volume "$spec")
    done
    if (export_gateway_env "host.docker.internal" && docker run --detach --name coderunner --restart unless-stopped \
      --publish 127.0.0.1:8222:8222 \
      --add-host host.docker.internal:host-gateway \
      --cpus "$CPUS" --memory "$MEMORY" --env CODERUNNER_PROFILE="$PROFILE" \
      --volume "$ASSETS_SRC/skills/user:/app/uploads/skills/user" \
      --volume "$ASSETS_SRC/outputs:/app/uploads/outputs" \
      --volume "$DATA_VOLUME:/data" \
      ${DOCKER_VOLUMES[@]+"${DOCKER_VOLUMES[@]}"} \
      --env CODERUNNER_API_TOKEN \
      "${GATEWAY_ENV_ARGS[@]}" \
      ${RUNTIME_ARGS[@]+"${RUNTIME_ARGS[@]}"} \
      "$IMAGE" > /dev/null); then
        wait_for_server || exit 1
    else
        echo "❌ Failed to start the coderunner container: docker logs coderunner"
        exit 1
    fi
}

# --------------------------------------------------------- host runtime ----

# Models run on CodeRunner's own llama.cpp, which setup fetches; an installed Ollama is used only with
# --runtime ollama. Then EmbeddingGemma 2 needs Ollama 0.36.0 and decision models 0.35.0: Homebrew installs are
# upgraded here; otherwise model setup (in the app or `coderunner setup`) fetches its own pinned copy on a Mac
# (leaving the Ollama app alone) or this explains how to update.
MIN_OLLAMA="0.36.0"
check_ollama_version() {
    [ "$RUNTIME" = "ollama" ] || return 0
    command -v ollama &> /dev/null || return 0
    local found
    found=$(ollama --version 2>/dev/null | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | tail -1)
    [ -n "$found" ] || return 0
    if [ "$(printf '%s\n%s\n' "$MIN_OLLAMA" "$found" | sort -V | head -1)" = "$MIN_OLLAMA" ]; then
        return 0
    fi
    echo "Ollama $found is older than $MIN_OLLAMA, which EmbeddingGemma 2 and decision models need."
    if [[ "$OSTYPE" == "darwin"* ]] && command -v brew &> /dev/null && brew list --formula ollama &> /dev/null; then
        brew upgrade ollama || echo "Warning: brew upgrade ollama failed."
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Model setup downloads its own copy of Ollama into $CODERUNNER_HOME/runtime."
        echo "If the Ollama app is running, update it from its menu (Restart to Update) or quit it first."
    else
        echo "Update it with the official script after reviewing it: curl -fsSL https://ollama.com/install.sh | sh"
    fi
}

# The host assistant needs Python 3.10 or later. macOS ships 3.9 with its command line tools and many Linux
# systems none at all, so where no newer one is found the installer fetches python-build-standalone's build
# (the one uv installs), pinned to a release and checked against that release's checksums.
PYTHON_VERSION="3.12.16"
PYTHON_RELEASE="20261110"

python_build() {          # "<platform> <sha256>" of the pinned build for this machine
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)   echo "aarch64-apple-darwin 2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd" ;;
        Darwin-x86_64)  echo "x86_64-apple-darwin b78a4c479f1964ec484880bee567568266f68da102269fb93a05fe8716b45f91" ;;
        Linux-x86_64)   echo "x86_64-unknown-linux-gnu 6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39" ;;
        Linux-aarch64|Linux-arm64)
                        echo "aarch64-unknown-linux-gnu b6a41defec4975d94b4ff1950236e7383e5c02ba40ea48c9ec33c66087a35aab" ;;
    esac
}

find_python() {           # a Python 3.10+ already on this machine
    local candidate
    for candidate in python3 python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
        if command -v "$candidate" &> /dev/null \
            && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2> /dev/null; then
            command -v "$candidate"
            return 0
        fi
    done
    return 1
}

fetch_python() {          # CodeRunner's own Python, under $CODERUNNER_HOME/runtime
    local build platform sha dir archive found
    build=$(python_build)
    [ -n "$build" ] || return 1
    platform=${build% *}
    sha=${build#* }
    dir="$CODERUNNER_HOME/runtime/python-$PYTHON_VERSION"
    if [ ! -x "$dir/python/bin/python3" ]; then
        archive="cpython-$PYTHON_VERSION+$PYTHON_RELEASE-$platform-install_only_stripped.tar.gz"
        echo "No Python 3.10 or later here: downloading Python $PYTHON_VERSION into $dir ..." >&2
        mkdir -p "$dir"
        if ! curl -fL --retry 3 -sS -o "$dir/$archive" \
            "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/${archive/+/%2B}"; then
            rm -f "$dir/$archive"
            return 1
        fi
        found=$( (shasum -a 256 "$dir/$archive" 2> /dev/null || sha256sum "$dir/$archive") | awk '{print $1}')
        if [ "$found" != "$sha" ]; then
            echo "❌ Python $PYTHON_VERSION ($archive) does not match its published checksum." >&2
            rm -f "$dir/$archive"
            return 1
        fi
        tar -xzf "$dir/$archive" -C "$dir" || return 1
        rm -f "$dir/$archive"
    fi
    [ -x "$dir/python/bin/python3" ] && echo "$dir/python/bin/python3"
}

# Where the model is set up: "app" (the default) or "terminal". The app's first-run screen shows the plan, the
# downloads and their progress, so on a desktop the installer leaves the gigabytes to it. A named model, an explicit
# --terminal-setup, or no screen to open the app on (an SSH session, Linux without X11 or Wayland) keeps the
# whole setup in this terminal.
setup_place() {
    if [ -n "$MODEL" ] || [ "$TERMINAL_SETUP" = "1" ]; then
        echo terminal
    elif [ -n "${SSH_CONNECTION:-}" ] || [ -n "${SSH_TTY:-}" ]; then
        echo terminal
    elif [[ "$OSTYPE" == linux* ]] && [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
        echo terminal
    else
        echo app
    fi
}

# A step of the host runtime failed: what is in place, what is not, and what to do. Search mode installs nothing
# else; otherwise the sandbox is ready by now. Always a failure, for the exit status.
host_runtime_failed() {     # host_runtime_failed <what failed> <what to do>
    if [ "$SEARCH" = "1" ]; then
        echo "❌ Search mode is not installed: $1."
    elif [ "$ASSISTANT" = "1" ]; then
        echo "❌ The sandbox is ready, but the assistant is not: $1."
    else
        echo "❌ The sandbox is ready, but the coderunner CLI is not: $1."
    fi
    echo "   $2"
    return 1
}

# A dedicated virtualenv holds the host assistant (`coderunner` CLI and
# daemon) and the Claude Desktop stdio proxy, independent of system Python.
setup_host_runtime() {
    local venv_dir="$CODERUNNER_HOME/venv" bin python again="Then run ./install.sh again with the same options."
    if [ ! -x "$venv_dir/bin/python" ]; then
        if ! python=$(find_python) && ! python=$(fetch_python); then
            host_runtime_failed "it needs Python 3.10 or later, which is not here and could not be downloaded" \
                "Install Python 3.10 or later. $again"
            return 1
        fi
        echo "Creating Python virtualenv at $venv_dir (from $python) ..."
        "$python" -m venv "$venv_dir" \
            || { host_runtime_failed "could not create a virtualenv at $venv_dir" "Fix the error above. $again"; return 1; }
    fi
    if ! "$venv_dir/bin/pip" install --quiet --upgrade "fastmcp==3.4.11" -e "${SCRIPT_DIR}[mcp]"; then
        # `coderunner sandbox reset` and the keeper run this with --no-assistant to create the VM again, offline too:
        # what they asked for is the sandbox, and the coderunner they run from is still there.
        if [ "$ASSISTANT" = "0" ] && [ -x "$venv_dir/bin/coderunner" ]; then
            echo "⚠️  Could not update the coderunner CLI in $venv_dir (pip failed above); this keeps the one already installed."
            return 0
        fi
        host_runtime_failed "could not install it into $venv_dir (pip failed above)" "Fix the error above. $again"
        return 1
    fi
    bin="$HOME/.local/bin"
    mkdir -p "$bin"
    ln -sf "$venv_dir/bin/coderunner" "$bin/coderunner"
    case ":$PATH:" in
        *":$bin:"*) ;;
        *) echo "Add $bin to your PATH to use the 'coderunner' command (or run $venv_dir/bin/coderunner)." ;;
    esac
    # What the next steps print, so each command works as typed: the full path when the folder is not on PATH yet.
    local cr="coderunner"
    local path_note=""
    case ":$PATH:" in
        *":$bin:"*) ;;
        *)
            cr="$bin/coderunner"
            case "${SHELL##*/}" in
                zsh) path_note="echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc   # then open a new terminal, to type just: coderunner" ;;
                bash) path_note="echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc   # then open a new terminal, to type just: coderunner" ;;
                *) path_note="Add $bin to your PATH (in your shell's startup file), then open a new terminal, to type just: coderunner" ;;
            esac ;;
    esac
    [ "$ASSISTANT" = "1" ] || return 0

    local runtime_args=()
    [ -n "$RUNTIME" ] && runtime_args=(--runtime "$RUNTIME")
    if [ "$SEARCH" = "1" ]; then
        check_ollama_version
        if ! "$venv_dir/bin/coderunner" setup --search --no-voice ${runtime_args[@]+"${runtime_args[@]}"}; then
            host_runtime_failed "its setup did not finish" "Fix the issue above and run: $cr setup --search"
            return 1
        fi
        if "$venv_dir/bin/coderunner" service install; then
            echo "✅ CodeRunner installed as a login service (search mode)."
        else
            echo "⚠️  Could not install the login service; start it with: coderunner up"
        fi
        echo
        echo "Next steps:"
        [ -n "$path_note" ] && echo "  $path_note"
        echo "  $cr files add ~/Documents                  index a folder (more with further adds)"
        echo "  $cr files sources add mail                 also messages, notes, calendar"
        echo "  claude mcp add coderunner-search -- $cr mcp --tools search"
        echo "  $cr find \"the lease for the apartment\"      search from the terminal"
        return 0
    fi

    # No model runtime installed here is fine: setup, in the app or in the terminal, fetches what it needs, checked
    # against its published checksum (llama.cpp everywhere, Core ML on Apple silicon; Ollama with --runtime ollama).
    check_ollama_version

    local place
    place=$(setup_place)
    if [ "$place" = "app" ]; then
        # Tokens and the network mode only; the app's first run downloads and checks the model.
        setup_args=(setup --no-models --network "$NETWORK_MODE" ${runtime_args[@]+"${runtime_args[@]}"})
    else
        setup_args=(setup --network "$NETWORK_MODE" ${runtime_args[@]+"${runtime_args[@]}"})
        # A rerun keeps the model already set up; a newer default for this Mac is offered in the model menu.
        if [ -n "$MODEL" ]; then setup_args+=(--model "$MODEL"); else setup_args+=(--keep-model); fi
    fi
    # A setup that did not finish still gets the login service, the next steps and the app (whose first run can
    # finish it), and fails the install at the end.
    local setup_failed=0
    if ! "$venv_dir/bin/coderunner" "${setup_args[@]}"; then
        setup_failed=1
        echo "⚠️  Setup did not finish. Fix the issue above and run: coderunner setup"
    fi
    # The service goes in before the app opens: it starts the daemon, and the app's own `coderunner up` waits for
    # that daemon instead of restarting it.
    if "$venv_dir/bin/coderunner" service install; then
        echo "✅ Assistant daemon installed as a login service."
    else
        echo "⚠️  Could not install the login service; start the assistant with: coderunner up"
    fi
    echo
    echo "Next steps:"
    [ -n "$path_note" ] && echo "  $path_note"
    echo "  $cr app                      open the app: tasks, the computer's screen, and setup if it did not finish"
    echo "  $cr chat                     talk to your assistant (approvals are asked in the terminal)"
    echo "  $cr status                   check the sandbox, model and daemon"
    echo "  $cr remote enable            reach it privately from your phone over Tailscale"
    echo "  See ASSISTANT.md for channels, connectors and the safety model."
    if [ "$place" = "app" ]; then
        # A reinstall over a home with a model already set up opens straight to the app, hence "if it shows".
        echo
        if [ "$OPEN_APP" = "0" ]; then
            echo "Open the app with: $cr app"
            echo "If it shows Set up your assistant, choose Download and set up to finish."
        elif "$venv_dir/bin/coderunner" app; then
            echo "The app is open. If it shows Set up your assistant, choose Download and set up to finish."
        else
            # The install itself is done; only the window did not open (Electron could not be fetched, say).
            echo "⚠️  The app did not open. Try again with: $cr app"
            echo "   Or set up the model in this terminal instead: $cr setup"
        fi
    fi
    if [ "$setup_failed" = "1" ]; then
        echo
        host_runtime_failed "its setup did not finish" "Fix the issue above and run: $cr setup"
        return 1
    fi
    return 0
}

# The sandbox runs in Apple's container tool, which needs a Mac with Apple silicon: on an Intel Mac the install
# stops here, before anything is downloaded or changed. Search mode needs no sandbox and still installs.
mac_without_apple_silicon() {
    [[ "$OSTYPE" == darwin* ]] && [ "$(uname -m)" != "arm64" ] \
        && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" != "1" ]       # not a Rosetta shell on Apple silicon
}

if [ "$SEARCH" = "1" ]; then
    ASSISTANT=1
    echo "Search mode: no sandbox VM is installed."
elif mac_without_apple_silicon; then
    echo "❌ CodeRunner needs a Mac with Apple silicon (M1 or later). This Mac has an Intel processor."
    echo "   Nothing was installed or changed. File search alone works here: ./install.sh --search"
    exit 1
else
    case "$OSTYPE" in
        darwin*) install_sandbox_macos ;;
        linux*) install_sandbox_linux ;;
        *)
            echo "❌ Unsupported system: $OSTYPE. Use macOS, Linux or Windows with WSL2."
            exit 1
            ;;
    esac
fi
setup_host_runtime
