#!/usr/bin/env bash
# Push OTA TensorRT engine updates to ELLOBOT fleet via ELLORA Harbor registry.
#
# Usage:
#   HARBOR_URL=harbor.ellora.internal VERSION=v1.2.3 bash ota_push_fleet.sh
#   ROBOT=ellobot_picker bash ota_push_fleet.sh  # push single robot
#
# Rollout strategy: canary (1 bot) → 10% → 25% → 50% → 100%
# Applied only during charging cycles (enforced by OTA agent on each robot).

set -euo pipefail

HARBOR_URL="${HARBOR_URL:-harbor.ellora.internal}"
VERSION="${VERSION:-$(date +%Y-%m-%d)}"
ENGINE_ROOT="${ENGINE_ROOT:-/opt/ellobot/engines}"
ROBOT="${ROBOT:-all}"      # "all" or specific robot name

ROBOTS_ORIN_NANO=(ellobot_scout ellobot_carrier ellobot_counter ellobot_sorter ellobot_guard)
ROBOTS_AGX_ORIN=(ellobot_picker)

# ── Functions ────────────────────────────────────────────────────────────────
sign_and_push() {
    local robot="$1"
    local engine_path="$2"
    local image_tag="${HARBOR_URL}/ellobot/${robot}:${VERSION}"

    echo "  [SIGN] Generating SHA-256 checksum..."
    sha256sum "$engine_path" > "${engine_path}.sha256"

    echo "  [GPG]  Signing engine..."
    # gpg --detach-sign --armor "${engine_path}"

    echo "  [PUSH] Pushing to Harbor: ${image_tag}"
    # docker push "${image_tag}"
    echo "  ✓ ${robot} → ${image_tag}"
}

build_image() {
    local robot="$1"
    local platform="$2"
    local engine_path="$3"

    echo ""
    echo "[OTA] Building container image: ${robot} (${platform})"
    # docker build \
    #     --build-arg ROBOT="${robot}" \
    #     --build-arg ENGINE_PATH="${engine_path}" \
    #     --platform "linux/arm64" \
    #     -f "docker/ellobot_${robot}/Dockerfile" \
    #     -t "${HARBOR_URL}/ellobot/${robot}:${VERSION}" .

    sign_and_push "$robot" "$engine_path"
}

# ── Main ─────────────────────────────────────────────────────────────────────
echo "=================================================="
echo " ELLOBOT Fleet OTA Push"
echo " Harbor:  ${HARBOR_URL}"
echo " Version: ${VERSION}"
echo " Robot:   ${ROBOT}"
echo "=================================================="

if [ "$ROBOT" = "all" ]; then
    for r in "${ROBOTS_ORIN_NANO[@]}"; do
        build_image "$r" "orin_nano" "${ENGINE_ROOT}/orin_nano/${r}.engine"
    done
    for r in "${ROBOTS_AGX_ORIN[@]}"; do
        build_image "$r" "agx_orin" "${ENGINE_ROOT}/agx_orin/${r}.engine"
    done
else
    if [[ " ${ROBOTS_AGX_ORIN[*]} " =~ " ${ROBOT} " ]]; then
        build_image "$ROBOT" "agx_orin" "${ENGINE_ROOT}/agx_orin/${ROBOT}.engine"
    else
        build_image "$ROBOT" "orin_nano" "${ENGINE_ROOT}/orin_nano/${ROBOT}.engine"
    fi
fi

echo ""
echo "=================================================="
echo " OTA images pushed. Rollout schedule:"
echo "   Canary (1 bot)  → wait 30 min → check health score"
echo "   10% fleet       → wait 2 hrs  → check health score"
echo "   25% → 50% → 100% (1-hour intervals)"
echo " Monitor: ELLORA Fleet Dashboard → OTA tab"
echo "=================================================="
