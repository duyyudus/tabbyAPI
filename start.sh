#!/bin/bash

# Allow a config file as the first argument, alongside the existing --config option.
if [ "$#" -gt 0 ]; then
    case "$1" in
        -*) ;;
        *.yml|*.yaml) set -- --config "$@" ;;
    esac
fi

# Paths relative to the caller's directory must name the same targets after
# the cd below. The shell expands ~ in "--config ~/a.yml" but not in
# "--config=~/a.yml", so those are expanded here too.
absolute() {
    case "$1" in
        ""|/*) printf '%s' "$1" ;;
        '~'/*) printf '%s/%s' "$HOME" "${1#\~/}" ;;
        *) printf '%s/%s' "$PWD" "$1" ;;
    esac
}
args=()
path_next=0
for arg in "$@"; do
    if [ "$path_next" -eq 1 ]; then
        arg="$(absolute "$arg")"
        path_next=0
    else
        case "$arg" in
            --config|--ngram-dir) path_next=1 ;;
            --config=*) arg="--config=$(absolute "${arg#--config=}")" ;;
            --ngram-dir=*) arg="--ngram-dir=$(absolute "${arg#--ngram-dir=}")" ;;
        esac
    fi
    args+=("$arg")
done
set -- "${args[@]}"

cd "$(dirname "$0")" || exit

if command -v uv >/dev/null 2>&1; then
    HAS_UV=1
else
    HAS_UV=0
fi

if [ -n "$CONDA_PREFIX" ]; then
    echo "It looks like you're in a conda environment. Skipping venv check."
else
    if [ ! -d "venv" ]; then
        echo "Venv doesn't exist! Creating one for you."

        if [ "$HAS_UV" -eq 1 ]; then
            echo "It looks like you're using uv. Running appropriate commands."
            uv venv venv -p 3.12
        else
            python3 -m venv venv
        fi

        if [ -f "start_options.json" ]; then
            echo "Removing old start_options.json"
            rm -rf start_options.json
        fi
    fi

    echo "Activating venv"

    # shellcheck source=/dev/null
    source venv/bin/activate
fi

python3 start.py "$@"
