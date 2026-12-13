#!/usr/bin/env bash
# Stage the repo, push to an HF bucket, build the container via kaniko, and
# run the tokbench job. Mirrors the documented workflow:
#   hf buckets create/sync -> hf containers create/build -> hf jobs run
set -uo pipefail

NS="${NS:-mfuntowicz}"
IMAGE="${IMAGE:-zztok-tokbench}"
BUCKET="${BUCKET:-zztok-tokbench-src}"
TAG="${TAG:-v1}"
BUILD_FLAVOR="${BUILD_FLAVOR:-t4-small}"
RUN_FLAVOR="${RUN_FLAVOR:-cpu-upgrade}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$ROOT/hf-app"

# ---------- 1. stage a clean build context ----------
echo "[stage] $STAGE"
rm -rf "$STAGE"
mkdir -p "$STAGE/vendor" "$STAGE/fixtures"
cp -r "$ROOT"/src "$ROOT"/include "$ROOT"/build.zig "$ROOT"/build.zig.zon "$STAGE"/
# vendor/tokbench without target/ and the download cache
(cd "$ROOT/vendor" && tar --exclude=tokbench/target --exclude=tokbench/data/_dl -cf - tokbench) \
    | (cd "$STAGE/vendor" && tar -xf -)
# only the 5 headline corpora the entrypoint uses (skip the other 19 + traces)
for c in english chinese japanese agentic-swe math-latex; do
    cp "$ROOT/fixtures/$c.txt" "$STAGE/fixtures/"
done
cp "$ROOT"/hf-deploy/Dockerfile "$ROOT"/hf-deploy/entrypoint.sh "$STAGE"/
du -sh "$STAGE"

# ---------- 2. bucket ----------
echo "[bucket] create $NS/$BUCKET (ignore exists)"
hf buckets create "$NS/$BUCKET" --private 2>&1 | tail -1 || true
echo "[bucket] sync $STAGE -> hf://buckets/$NS/$BUCKET/app"
hf buckets sync "$STAGE" "hf://buckets/$NS/$BUCKET/app" 2>&1 | tail -3

# ---------- 3. container repo ----------
echo "[container] create $NS/$IMAGE (idempotent)"
hf containers create "$NS/$IMAGE" --private --exist-ok 2>&1 | tail -1 || true

# ---------- 4. build (kaniko job) ----------
echo "[build] flavor=$BUILD_FLAVOR tag=cr.hf.co/$NS/$IMAGE:$TAG"
hf containers build --job --flavor "$BUILD_FLAVOR" \
    -t "cr.hf.co/$NS/$IMAGE:$TAG" \
    "hf://buckets/$NS/$BUCKET/app" 2>&1 | tail -25
# `| tail` masks the exit code; check the build's own status (PIPESTATUS[0]).
BUILD_RC=${PIPESTATUS[0]}
if [ "$BUILD_RC" -ne 0 ]; then
    echo "[build] FAILED (rc=$BUILD_RC) — image not pushed; aborting before run"
    exit "$BUILD_RC"
fi

# ---------- 5. run ----------
if [ "${SKIP_RUN:-0}" = "1" ]; then
    echo "[run] skipped (SKIP_RUN=1); image built only"
    exit 0
fi
echo "[run] flavor=$RUN_FLAVOR"
# `hf jobs run` requires a COMMAND arg; pass the entrypoint explicitly
# (overrides the image CMD). Streams logs until completion.
hf jobs run --flavor "$RUN_FLAVOR" --name "zztok-tokbench-$(date +%s)" \
    "cr.hf.co/$NS/$IMAGE:$TAG" /app/entrypoint.sh