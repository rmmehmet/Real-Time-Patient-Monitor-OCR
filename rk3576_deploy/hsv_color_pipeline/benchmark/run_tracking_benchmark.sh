#!/usr/bin/env bash
# run_tracking_benchmark.sh
# ==========================
# Screen tracking ACIK durumda (varsayilan - hicbir --no-screen-tracking
# bayragi verilmez) tek komutla value + label + performans benchmark'ini
# calistirir ve sonunda tek bir PNG dashboard uretir. Baseline/karsilastirma
# YOK - sadece tracking'in kendi sonuclarini olcmek icin.
#
# Kullanim (--engine belirtilmezse varsayilan "board" - gercek RK3576 karti):
#   ./run_tracking_benchmark.sh \
#       --det-model ./det.rknn --rec-model ./rec.rknn --char-dict ./latin_dict.txt
#
# --video verilmezse bu klasordeki "MH Vitals.mp4" kullanilir.
# --core sadece --engine board icin anlamli (varsayilan: auto).
# --engine onnx/rknn-sim verirsen PC/WSL'de mantik dogrulamasi icin de calisir.
#
# Uretilen dosyalar (bu script'in calistirildigi klasorde):
#   value_report_tracking.csv, label_report_raw_tracking.csv,
#   label_report_canonical_tracking.csv, perf_report_tracking.csv,
#   perf_summary_tracking.csv, full_benchmark_summary_tracking_board.png

set -euo pipefail

ENGINE="board"
VIDEO=""
DET_MODEL=""
REC_MODEL=""
CHAR_DICT=""
CORE="auto"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine) ENGINE="$2"; shift 2 ;;
        --video) VIDEO="$2"; shift 2 ;;
        --det-model) DET_MODEL="$2"; shift 2 ;;
        --rec-model) REC_MODEL="$2"; shift 2 ;;
        --char-dict) CHAR_DICT="$2"; shift 2 ;;
        --core) CORE="$2"; shift 2 ;;
        *) echo "Bilinmeyen argüman: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$DET_MODEL" || -z "$REC_MODEL" || -z "$CHAR_DICT" ]]; then
    echo "Kullanim: $0 --engine board --det-model ./det.rknn --rec-model ./rec.rknn --char-dict ./latin_dict.txt [--video ./MH\ Vitals.mp4] [--core auto]" >&2
    exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

VIDEO_ARGS=()
if [[ -n "$VIDEO" ]]; then
    VIDEO_ARGS=(--video "$VIDEO")
fi

echo "===== 1/4: VALUE benchmark ====="
python3 benchmark_board.py --engine "$ENGINE" "${VIDEO_ARGS[@]}" \
    --det-model "$DET_MODEL" --rec-model "$REC_MODEL" --char-dict "$CHAR_DICT" --core "$CORE" \
    --output value_report_tracking.csv

echo "===== 2/4: LABEL benchmark ====="
python3 label_benchmark_board.py --engine "$ENGINE" "${VIDEO_ARGS[@]}" \
    --det-model "$DET_MODEL" --rec-model "$REC_MODEL" --char-dict "$CHAR_DICT" --core "$CORE" \
    --raw-report label_report_raw_tracking.csv --canonical-report label_report_canonical_tracking.csv

echo "===== 3/4: PERFORMANS benchmark ====="
python3 perf_benchmark_board.py --engine "$ENGINE" "${VIDEO_ARGS[@]}" \
    --det-model "$DET_MODEL" --rec-model "$REC_MODEL" --char-dict "$CHAR_DICT" --core "$CORE" \
    --report perf_report_tracking.csv --summary perf_summary_tracking.csv

echo "===== 4/4: Dashboard (PNG) ====="
python3 full_benchmark_summary_board.py \
    --value-report value_report_tracking.csv \
    --label-raw-report label_report_raw_tracking.csv \
    --label-canonical-report label_report_canonical_tracking.csv \
    --perf-report perf_report_tracking.csv --perf-summary perf_summary_tracking.csv \
    --output full_benchmark_summary_tracking_board.png \
    --title "RK3576 Full Benchmark (Screen Tracking)"

echo ""
echo "Bitti. Uretilen dosyalar:"
echo "  value_report_tracking.csv"
echo "  label_report_raw_tracking.csv"
echo "  label_report_canonical_tracking.csv"
echo "  perf_report_tracking.csv / perf_summary_tracking.csv"
echo "  full_benchmark_summary_tracking_board.png"
