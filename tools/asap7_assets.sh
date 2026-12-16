#!/usr/bin/env bash
# Source from the ASAP7 flows to use the same verified ORFS platform release.

_asap7_asset_matches() {
    local file=$1 expected=$2 actual
    [[ -f $file ]] || return 1
    actual=$(sha256sum < "$file") || return 1
    [[ ${actual%% *} == "$expected" ]]
}

_asap7_fetch_asset() (
    local url=$1 destination=$2 digest=$3 path=$4 target temporary
    target=$destination/${path##*/}
    target=${target%.gz}
    if _asap7_asset_matches "$target" "$digest"; then
        return 0
    fi

    # Put the downloaded file on the destination filesystem before publication.
    temporary=$(mktemp -d "$destination/.asap7-download.XXXXXXXX") || return 1
    trap 'rm -f -- "$temporary/download" "$temporary/asset"; rmdir -- "$temporary"' EXIT
    curl --retry 3 -fsSL "$url/$path" -o "$temporary/download" || return 1
    if [[ $path == *.gz ]]; then
        gzip -dc "$temporary/download" > "$temporary/asset" || return 1
    else
        mv -- "$temporary/download" "$temporary/asset" || return 1
    fi
    if ! _asap7_asset_matches "$temporary/asset" "$digest"; then
        printf 'ASAP7 asset failed SHA-256 verification: %s\n' "$path" >&2
        return 1
    fi
    mv -fT -- "$temporary/asset" "$target"
)

asap7_assets() {
    local mode=${1:-} digest path destination family version
    local rev=b0352f38bfe3b3f6488e036a24ee76fe4c902a45
    local url="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$rev/flow/platforms/asap7"
    local manifest
    case $mode in
        synth|route) ;;
        *)
            printf 'Usage: asap7_assets synth|route\n' >&2
            return 2
            ;;
    esac
    manifest=$(dirname -- "${BASH_SOURCE[0]}")/asap7_assets.sha256

    PLATFORM=${XDG_CACHE_HOME:-$HOME/.cache}/neonsilicon/asap7-${rev:0:8}
    ASAP7_DIR=${ASAP7_DIR:-$PLATFORM}
    mkdir -p -- "$PLATFORM" "$ASAP7_DIR" || return 1
    PLATFORM=$(realpath -- "$PLATFORM") || return 1
    ASAP7_DIR=$(realpath -- "$ASAP7_DIR") || return 1
    export PLATFORM ASAP7_DIR

    while read -r digest path; do
        if [[ $mode == synth && $path != lib/NLDM/*_RVT_TT_* ]]; then
            continue
        fi
        destination=$PLATFORM
        if [[ $path == lib/NLDM/* ]]; then
            destination=$ASAP7_DIR
        fi
        _asap7_fetch_asset "$url" "$destination" "$digest" "$path" || return 1
    done < "$manifest" || return 1

    ASAP7_SEQ="$ASAP7_DIR/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
    ASAP7_COMB_ARGS=
    for family in SIMPLE INVBUF AO OA; do
        version=211120
        if [[ $family == INVBUF ]]; then
            version=220122
        fi
        ASAP7_COMB_ARGS+=" -liberty \"$ASAP7_DIR/asap7sc7p5t_${family}_RVT_TT_nldm_${version}.lib\""
    done
}
