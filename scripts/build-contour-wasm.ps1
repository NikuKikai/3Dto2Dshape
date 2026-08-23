$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$source = Join-Path $projectRoot 'src\lib\2DRenderStages\partShaping\wasm\contour_extraction.cpp'
$outputDir = Join-Path $projectRoot 'public\wasm'
$outputJs = Join-Path $outputDir 'contour-extraction.js'

if (-not (Get-Command em++ -ErrorAction SilentlyContinue)) {
    throw 'em++ was not found. Install and activate Emscripten before running this script.'
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

em++ $source `
    -O3 `
    -std=c++17 `
    -s WASM=1 `
    -s MODULARIZE=1 `
    -s EXPORT_NAME=ContourExtractionModule `
    -s EXPORTED_FUNCTIONS="['_malloc','_free','_extract_loops_from_mask']" `
    -s EXPORTED_RUNTIME_METHODS="['HEAPU8','HEAPU32','HEAP32']" `
    -s ALLOW_MEMORY_GROWTH=1 `
    -o $outputJs
