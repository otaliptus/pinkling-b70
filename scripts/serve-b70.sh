#!/usr/bin/env bash
# Single-stream Intel Arc Pro B70 (32 GB) launcher for pi + Inkling-2-Mini (NextSYCL + DSpark).
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'EOF'
Usage: serve-b70.sh

Required environment variables (or place files in ./runtime-b70 and ./models):
  RUNTIME          Directory with nextsycl, libnextsycl-llm.so, silo/libnextsycl-inkling2.so
  TARGET           Target GGUF (Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf)
  DRAFT            DSpark GGUF (dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf)
  API_KEY_FILE     File containing the HTTP Bearer key

Optional tuning knobs:
  PORT             Host port (default: 18081)
  BIND_HOST        Host bind IP (default: 127.0.0.1)
  DOCKER_NETWORK   Optional external Docker network to attach the server container to (e.g. pinkling-net for Harbor)
  KV               Target full-attention KV format: q8 (default, 146-150 tok/s at 40K-100K, up to 672K ctx) or f16 (bit-exact)
  CTX              Context window in tokens (default: 262144; max 688128 on q8 w/ DSpark, 375808 on f16)
  EFFORT           Server default reasoning effort: low | medium | high | max (default: high = 0.9)
  DRAFTS           DSpark proposals per verify step (default: 6)
  DRAFT_PMIN       DSpark proposal confidence cutoff (default: 0.65)
  PROMPT_CACHE_MIB Host ring-shared KV checkpoint cache budget in MiB (default: 6144)
  THINK_BUDGET     Optional server-wide token cap on <|content_thinking|> (default: unset / unlimited)
  RENDER_DEVICE    DRM render node (default: /dev/dri/renderD128)
  SYCL_IMAGE       oneAPI container image (default: strata-sycl-dev)
  DETACH           Set DETACH=1 to run container in background and wait for /health
EOF
    exit 0
fi

repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
runtime=$(realpath -e "${RUNTIME:-$repo_root/runtime-b70}")
target=$(realpath -e "${TARGET:?set TARGET to Inkling-2-Mini-Uncensored-pi-adapted-AD-Q4_K.gguf}")
draft=$(realpath -e "${DRAFT:?set DRAFT to dspark-Inkling-2-Mini-Q8_0-sub32k-unc.gguf}")
key_file=$(realpath -e "${API_KEY_FILE:?set API_KEY_FILE to a bearer key file}")

port=${PORT:-18081}
bind_host=${BIND_HOST:-127.0.0.1}
kv=${KV:-q8}
context=${CTX:-262144}
effort=${EFFORT:-high}
drafts=${DRAFTS:-6}
pmin=${DRAFT_PMIN:-0.65}
cache_mib=${PROMPT_CACHE_MIB:-6144}
dev=${RENDER_DEVICE:-/dev/dri/renderD128}
img=${SYCL_IMAGE:-strata-sycl-dev}
name="pinkling-b70-$port"

for file in "$runtime/nextsycl" "$runtime/libnextsycl-llm.so" "$runtime/silo/libnextsycl-inkling2.so" "$target" "$draft" "$key_file"; do
    [[ -s "$file" ]] || { echo "Missing required file: $file" >&2; exit 1; }
done

docker_flags=(--rm --init --name "$name" --stop-timeout 10)
if [[ ${DETACH:-0} == 1 ]]; then
    docker_flags+=(-d)
fi

extra_env=()
if [[ -n ${THINK_BUDGET:-} ]]; then
    extra_env+=(-e "NS_THINK_BUDGET=$THINK_BUDGET")
fi

if [[ ${DETACH:-0} == 1 ]]; then
    docker run "${docker_flags[@]}" \
        --device "$dev" -p "$bind_host:$port:18081" \
        --mount "type=bind,src=$runtime,dst=/runtime,readonly" \
        --mount "type=bind,src=$target,dst=/models/inkling.gguf,readonly" \
        --mount "type=bind,src=$draft,dst=/models/dspark.gguf,readonly" \
        --mount "type=bind,src=$key_file,dst=/run/inference.key,readonly" \
        -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -e NS_IN_IMAGE=1 -e NS_LIB_FROM_DISK=1 \
        -e NEXTSYCL_LIB=/runtime/libnextsycl-llm.so -e NS_SILO_DIR=/runtime/silo -e NS_SILO_REQUIRED=1 \
        -e NS_INK2_KV="$kv" -e NS_INK2_WIDE_PREFILL="${WIDE_PREFILL:-1}" -e NS_INK2_CHUNK="${PREFILL_CHUNK:-}" \
        -e NS_API_KEY_FILE=/run/inference.key -e NS_FULL_VOCAB=1 \
        -e NS_INK2_DRAFT=/models/dspark.gguf -e NS_INK2_DRAFTS="$drafts" -e NS_INK2_DRAFT_PMIN="$pmin" \
        "${extra_env[@]}" \
        --entrypoint bash "$img" -lc '
            source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
            exec /runtime/nextsycl serve /models/inkling.gguf --gpu 0 --name inkling-2-mini \
                --ctx "$1" --prompt-cache-mib "$2" --parallel 1 --host 0.0.0.0 --port 18081 --effort "$3"
        ' -- "$context" "$cache_mib" "$effort" >/dev/null

    health_host=$bind_host
    [[ $health_host == 0.0.0.0 ]] && health_host=127.0.0.1
    echo -n "Waiting for $name on http://$health_host:$port/health "
    for _ in $(seq 1 90); do
        if curl -sf "http://$health_host:$port/health" >/dev/null 2>&1; then
            if [[ -n ${DOCKER_NETWORK:-} ]]; then
                docker network inspect "$DOCKER_NETWORK" >/dev/null 2>&1 || docker network create "$DOCKER_NETWORK" >/dev/null
                docker network connect "$DOCKER_NETWORK" "$name" 2>/dev/null || true
            fi
            echo " ready."
            exit 0
        fi
        echo -n "."
        sleep 1
    done
    echo " timed out." >&2
    docker logs --tail 40 "$name" >&2 || true
    exit 1
fi

exec docker run "${docker_flags[@]}" \
    --device "$dev" -p "$bind_host:$port:18081" \
    --mount "type=bind,src=$runtime,dst=/runtime,readonly" \
    --mount "type=bind,src=$target,dst=/models/inkling.gguf,readonly" \
    --mount "type=bind,src=$draft,dst=/models/dspark.gguf,readonly" \
    --mount "type=bind,src=$key_file,dst=/run/inference.key,readonly" \
    -e ONEAPI_DEVICE_SELECTOR=level_zero:0 -e NS_IN_IMAGE=1 -e NS_LIB_FROM_DISK=1 \
    -e NEXTSYCL_LIB=/runtime/libnextsycl-llm.so -e NS_SILO_DIR=/runtime/silo -e NS_SILO_REQUIRED=1 \
    -e NS_INK2_KV="$kv" -e NS_INK2_WIDE_PREFILL="${WIDE_PREFILL:-1}" -e NS_INK2_CHUNK="${PREFILL_CHUNK:-}" \
    -e NS_API_KEY_FILE=/run/inference.key -e NS_FULL_VOCAB=1 \
    -e NS_INK2_DRAFT=/models/dspark.gguf -e NS_INK2_DRAFTS="$drafts" -e NS_INK2_DRAFT_PMIN="$pmin" \
    "${extra_env[@]}" \
    --entrypoint bash "$img" -lc '
        source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
        exec /runtime/nextsycl serve /models/inkling.gguf --gpu 0 --name inkling-2-mini \
            --ctx "$1" --prompt-cache-mib "$2" --parallel 1 --host 0.0.0.0 --port 18081 --effort "$3"
    ' -- "$context" "$cache_mib" "$effort"
