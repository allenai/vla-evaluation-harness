#!/usr/bin/env bash
# Build Docker images locally.
# Usage:
#   docker/build.sh                                 # build all (community images and gated ones without --accept-license skipped)
#   docker/build.sh libero                          # build a single benchmark image
#   docker/build.sh --tag 0.1.0                     # build all with a specific tag
#   docker/build.sh behavior1k --accept-license behavior1k
#                                                   # opt in to a gated image's licence
#   docker/build.sh --accept-license behavior1k --accept-license robodojo
#                                                   # build all + opt in to multiple gated images
set -euo pipefail

TAG="latest"
BASE_IMAGE=""
TARGET=""
ACCEPTED_LICENSES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)              TAG="$2"; shift 2 ;;
    --base-image)       BASE_IMAGE="$2"; shift 2 ;;
    --accept-license)   ACCEPTED_LICENSES+=("$2"); shift 2 ;;
    -h|--help)
      sed -n '2,/^[^#]/{ s/^# \?//p; }' "$0"
      exit 0 ;;
    -*)                 echo "Unknown flag: $1"; exit 1 ;;
    *)                  TARGET="$1"; shift ;;
  esac
done

BENCHMARKS=(simpler libero libero_pro libero_plus libero_mem libero_dynamic robocerebra maniskill2 calvin mikasa_robo vlabench robotwin robocasa robocasa365 kinetix robomme molmospaces behavior1k duobench robodojo ladder_simpler ladder_robot_arena ladder_robolab)

# Community-supported images: kept buildable by name, skipped when building all (see README "Docker Images").
COMMUNITY=(duobench robocerebra maniskill2 kinetix libero_mem libero_dynamic mikasa_robo vlabench ladder_simpler ladder_robot_arena ladder_robolab behavior1k)

# Derived images that extend a benchmark image instead of base
DERIVED_BENCHMARKS=(simpler_groot simpler_xvla)

# Images whose Dockerfile gates the build behind an ``ARG ACCEPT_*=YES``
# build-arg.  Map: image-name → "<arg-name> <licence-url>".  Adding a new
# gated image means one line here — no CLI flag changes required.
declare -A EULA_GATED=(
  [behavior1k]="ACCEPT_NVIDIA_EULA https://docs.omniverse.nvidia.com/eula/"
  [robodojo]="ACCEPT_NVIDIA_EULA https://docs.omniverse.nvidia.com/eula/"
  [ladder_robolab]="ACCEPT_NVIDIA_EULA https://docs.omniverse.nvidia.com/eula/"
)

REGISTRY="ghcr.io/allenai/vla-evaluation-harness"
LOCAL_PREFIX="vla-eval"  # community images: built locally as vla-eval/<image>:<tag>

# Default BASE_IMAGE follows TAG unless explicitly overridden
BASE_IMAGE="${BASE_IMAGE:-${REGISTRY}/base:${TAG}}"

# Derive harness version via hatch-vcs (PEP 440 compliant).
# Both layers (NO_COLOR=1 + -q on each tool): hatch writes ANSI escapes and a
# "Inspecting build dependencies" status line to stdout even without a TTY, and
# either alone leaks one or the other into the captured value, which breaks
# setuptools-scm parsing inside the Docker build.
# Env override lets a post-tag checkout (e.g. tag + build fixes) stamp the release version.
HARNESS_VERSION="${HARNESS_VERSION:-$(NO_COLOR=1 uvx -q hatch -q version 2>/dev/null || echo "0.0.0")}"

is_license_accepted() {
  local n="$1"
  for a in "${ACCEPTED_LICENSES[@]+"${ACCEPTED_LICENSES[@]}"}"; do
    [[ "$a" == "$n" ]] && return 0
  done
  return 1
}

is_derived() {
  local n="$1"
  for d in "${DERIVED_BENCHMARKS[@]}"; do
    [[ "$d" == "$n" ]] && return 0
  done
  return 1
}

build_image() {
  local name="$1"
  local image_name="${name//_/-}"
  local dockerfile="docker/Dockerfile.${name}"
  local image_tag="${REGISTRY}/${image_name}:${TAG}"
  # community images are never published: a registry-free name, so nothing can pull a stale copy
  [[ " ${COMMUNITY[*]} " == *" $name "* ]] && image_tag="${LOCAL_PREFIX}/${image_name}:${TAG}"
  local build_args=()

  if is_derived "$name"; then
    local parent="${name%%_*}"
    local parent_image="${parent//_/-}"
    build_args=(
      --build-arg "BASE_IMAGE=${REGISTRY}/${parent_image}:${TAG}"
      --build-arg "HARNESS_VERSION=${HARNESS_VERSION}"
    )
  elif [[ "$name" != "base" ]]; then
    build_args=(--build-arg "BASE_IMAGE=${BASE_IMAGE}" --build-arg "HARNESS_VERSION=${HARNESS_VERSION}")
  fi

  if [[ -n "${EULA_GATED[$name]:-}" ]]; then
    read -r arg_name url <<< "${EULA_GATED[$name]}"
    if ! is_license_accepted "$name"; then
      echo "Skipping ${image_tag}: pass --accept-license ${name} to build it"
      echo "  See ${url}"
      return 0
    fi
    build_args+=(--build-arg "${arg_name}=YES")
  fi

  echo "========================================="
  echo "Building: ${image_tag}"
  echo "========================================="
  docker build -t "${image_tag}" -f "${dockerfile}" "${build_args[@]+"${build_args[@]}"}" .
}

if [[ -n "$TARGET" ]]; then
  if [[ "$TARGET" != "base" ]]; then
    found=false
    target_is_derived=false
    for b in "${BENCHMARKS[@]}"; do
      [[ "$b" == "$TARGET" ]] && found=true && break
    done
    for b in "${DERIVED_BENCHMARKS[@]}"; do
      [[ "$b" == "$TARGET" ]] && found=true && target_is_derived=true && break
    done
    if ! $found; then
      echo "ERROR: Unknown image '${TARGET}'. Available: base ${BENCHMARKS[*]} ${DERIVED_BENCHMARKS[*]}"
      exit 1
    fi
    build_image base
    if $target_is_derived; then
      parent="${TARGET%%_*}"
      build_image "$parent"
    fi
  fi
  build_image "$TARGET"
else
  build_image base
  for b in "${BENCHMARKS[@]}"; do
    # community images build only when named, here or through --accept-license
    if [[ " ${COMMUNITY[*]} " != *" $b "* ]] || is_license_accepted "$b"; then build_image "$b"; fi
  done
  for b in "${DERIVED_BENCHMARKS[@]}"; do
    build_image "$b"
  done
fi
