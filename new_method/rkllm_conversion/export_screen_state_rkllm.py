from rkllm.api import RKLLM
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

"""
Qwen2.5-0.5B-Instruct -> .rkllm for RK3576 (screen_state_classifier's
board-side backend). See new_method/docs/superpowers/specs/
2026-07-31-phase-c-screen-state-rkllm-design.md for the full design.
"""

modelpath = os.path.expanduser('~/Qwen2.5-0.5B-Instruct')
llm = RKLLM()

ret = llm.load_huggingface(model=modelpath, model_lora=None, device='cuda', dtype="float32", custom_config=None, load_weight=True)
if ret != 0:
    print('Load model failed!')
    exit(ret)

dataset = "./screen_state_data_quant.json"
target_platform = "RK3576"
# RK3576's NPU is a single block (this project's own rk3576_deploy/
# engines.py already documented this from the RK3576 datasheet, empirically
# confirmed against the OCR det/rec models) - NOT RK3588's 3-core NPU.
num_npu_core = 1
quantized_dtype = "W4A16"

ret = llm.build(
    do_quantization=True, optimization_level=1, quantized_dtype=quantized_dtype,
    quantized_algorithm="normal", target_platform=target_platform, num_npu_core=num_npu_core,
    extra_qparams=None, dataset=dataset, hybrid_rate=0, max_context=1024,
)
if ret != 0:
    print('Build model failed!')
    exit(ret)

ret = llm.export_rkllm(f"./qwen2.5-0.5b-instruct_{quantized_dtype}_{target_platform}.rkllm")
if ret != 0:
    print('Export model failed!')
    exit(ret)

print("export OK")
