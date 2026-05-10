#!/bin/bash
# ============================================================================
# O1-Pro-DEV — Test Runner Script
# ============================================================================
# Checks for GPU/Triton availability, runs all 13 tests,
# generates charts, and outputs a summary.
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================================"
echo "O1-Pro-DEV — Test Runner"
echo "============================================================================"

# ---------------------------------------------------------------------------
# 1. Check for GPU/Triton availability
# ---------------------------------------------------------------------------
echo ""
echo "[1/4] Checking GPU/Triton availability..."

HAS_CUDA=false
HAS_TRITON=false

if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    HAS_CUDA=true
    echo "  ✅ CUDA GPU detected"
    GPU_INFO=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "Unknown GPU")
    echo "  📊 GPU: $GPU_INFO"
else
    echo "  ⚠️  No CUDA GPU detected — CPU-only mode"
fi

if python3 -c "import triton" 2>/dev/null; then
    HAS_TRITON=true
    echo "  ✅ Triton available"
    TRITON_VER=$(python3 -c "import triton; print(triton.__version__)" 2>/dev/null || echo "unknown")
    echo "  📊 Triton version: $TRITON_VER"
else
    echo "  ⚠️  Triton not available — using PyTorch fallbacks"
fi

# ---------------------------------------------------------------------------
# 2. Check kernel imports
# ---------------------------------------------------------------------------
echo ""
echo "[2/4] Checking kernel imports..."

if python3 -c "
import sys
sys.path.insert(0, '.')
from kernels.parallel_ssm_scan import parallel_ssm_scan
from kernels.fused_cross_entropy import fast_cross_entropy_loss
from kernels.fused_rmsnorm import fused_rms_norm, fused_rms_norm_gated
from kernels.fused_rope import fused_rope
from kernels.fused_swiglu import fused_swiglu
from kernels.grouped_gemm import grouped_gemm_forward
print('  ✅ All kernel modules imported successfully')
" 2>/dev/null; then
    echo ""
else
    echo "  ⚠️  Some kernel imports failed — check kernels/ directory"
fi

# ---------------------------------------------------------------------------
# 3. Run all 13 tests
# ---------------------------------------------------------------------------
echo ""
echo "[3/4] Running all 13 tests..."
echo "----------------------------------------------------------------------------"

python3 run_fused_tests.py

# ---------------------------------------------------------------------------
# 4. Output summary
# ---------------------------------------------------------------------------
echo ""
echo "[4/4] Generating summary..."
echo "----------------------------------------------------------------------------"

RESULTS_FILE="test_results/test_results.json"

if [ -f "$RESULTS_FILE" ]; then
    echo "  📋 Results file: $RESULTS_FILE"

    # Count test results
    PASSED=$(python3 -c "import json; d=json.load(open('$RESULTS_FILE')); print(sum(1 for t in d['tests'].values() if t.get('status')=='PASSED'))" 2>/dev/null || echo "?")
    FAILED=$(python3 -c "import json; d=json.load(open('$RESULTS_FILE')); print(sum(1 for t in d['tests'].values() if t.get('status')=='FAILED'))" 2>/dev/null || echo "?")
    SKIPPED=$(python3 -c "import json; d=json.load(open('$RESULTS_FILE')); print(sum(1 for t in d['tests'].values() if t.get('status')=='SKIPPED'))" 2>/dev/null || echo "?")

    echo ""
    echo "  ✅ Passed:  $PASSED/13"
    echo "  ❌ Failed:  $FAILED/13"
    echo "  ⏭️  Skipped: $SKIPPED/13"
else
    echo "  ⚠️  Results file not found: $RESULTS_FILE"
fi

# List generated charts
echo ""
echo "  📊 Generated charts:"
if [ -d "test_results" ]; then
    for f in test_results/*.png; do
        if [ -f "$f" ]; then
            echo "    → $(basename "$f")"
        fi
    done
fi

echo ""
echo "============================================================================"
echo "Test run complete!"
echo "  CUDA:    $HAS_CUDA"
echo "  Triton:  $HAS_TRITON"
echo "  Results: $RESULTS_FILE"
echo "============================================================================"
