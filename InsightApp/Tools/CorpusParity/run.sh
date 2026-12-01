#!/bin/bash
# Compile and run the Swift parity harness against the real corpus artifacts.
#
# Compiles the Corpus sources directly rather than via `swift build`, because
# the package build also invokes coremlc on the .mlpackage resources, which is
# slow and irrelevant to verifying retrieval arithmetic.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
APP="$ROOT/InsightApp"
RES="$APP/Sources/InsightApp/Resources"
OUT="${TMPDIR:-/tmp}/CorpusParity"
SDK="$(xcrun --sdk macosx --show-sdk-path)"

mkdir -p "$OUT"
# Only the files the retrieval path needs: no SwiftUI views, no SwiftData models.
swiftc -O -swift-version 6 -sdk "$SDK" -target arm64-apple-macosx15.0 \
  -framework Accelerate \
  "$APP/Sources/InsightApp/Services/Corpus/MappedFile.swift" \
  "$APP/Sources/InsightApp/Services/Corpus/VectorMatrix.swift" \
  "$APP/Sources/InsightApp/Services/Corpus/TopK.swift" \
  "$APP/Sources/InsightApp/Services/Corpus/CorpusDatabase.swift" \
  "$APP/Sources/InsightApp/Services/Corpus/TextNormalizer.swift" \
  "$APP/Sources/InsightApp/Services/Corpus/HybridSearchIndex.swift" \
  "$APP/Sources/InsightApp/Models/Author.swift" \
  "$APP/Sources/InsightApp/Models/SearchMode.swift" \
  "$APP/Sources/InsightApp/Models/Paragraph.swift" \
  "$APP/Sources/InsightApp/Extensions/BahaiLibraryURLMapper.swift" \
  "$APP/Tools/CorpusParity/main.swift" \
  -o "$OUT/CorpusParity"

exec "$OUT/CorpusParity" "$RES" "$1"
