#!/bin/sh
# Keep the entry point last so a partial download cannot start the install.
install_coderunner() (
    set -eu
    umask 077
    revision=a555d164d3f43e780119d947ae372b0805b77674
    digest=99c167809402e88b897855a4bd2492acb68583091564ce642fbac464890ec83e
    if [ "$(id -u)" = 0 ]; then
        echo "Run this as your own user without sudo." >&2
        exit 1
    fi
    case "$(uname -s)" in
        Darwin|Linux) ;;
        *) echo "CodeRunner needs a Mac with Apple silicon or Linux with Docker." >&2; exit 1 ;;
    esac
    # The app runs from this directory after setup. Keep it separate from user data.
    root="${HOME:?}/.local/share/coderunner/releases"
    mkdir -p "$root"
    stage=$(mktemp -d "$root/.download.XXXXXXXX")
    trap 'rm -rf "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    archive="$stage/source.tar.gz"
    echo "Downloading CodeRunner…"
    curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 2 --connect-timeout 15 --max-time 300 \
        "https://codeload.github.com/instavm/coderunner/tar.gz/$revision" -o "$archive"
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum < "$archive")
    else
        actual=$(shasum -a 256 < "$archive")
    fi
    if [ "${actual%% *}" != "$digest" ]; then
        echo "The download could not be verified. Setup stopped. Please try again later." >&2
        exit 1
    fi
    tar -xzf "$archive" -C "$stage"
    source="$stage/coderunner-$revision"
    test -f "$source/install.sh"
    if [ "${1:-}" = --help ] || [ "${1:-}" = -h ]; then
        /bin/bash "$source/install.sh" --help
        exit 0
    fi
    # Never overwrite an existing installation or run a previously edited checkout.
    release=$(mktemp -d "$root/$revision.XXXXXXXX")
    mv "$source" "$release/app"
    cd "$release/app"
    echo "Starting setup. CodeRunner will keep your existing settings."
    # With curl | sh, setup needs its own input for password and replacement prompts.
    if ( : < /dev/tty ) 2>/dev/null; then
        /bin/bash ./install.sh "$@" </dev/tty
    else
        /bin/bash ./install.sh "$@" </dev/null
    fi
)
{ install_coderunner "$@"; }
