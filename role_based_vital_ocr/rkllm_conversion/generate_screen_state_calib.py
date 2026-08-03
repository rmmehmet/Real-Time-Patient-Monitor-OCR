from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model-dir", help="Path to Qwen2.5-0.5B-Instruct dir", required=True)
ap.add_argument("-o", "--output-file", default="./data_quant.json")
ap.add_argument("--max_new_tokens", default=16, type=int)
ap.add_argument("--temperature", default=0.3, type=float)
args = ap.parse_args()

# Same 5-category system prompt and JSON-summary user-prompt format as
# new_method/core/screen_state_classifier.py (SYSTEM_PROMPT/build_user_prompt)
# - calibration data must exercise the SAME prompt shape the real deployed
# model will see, not the rknn-llm repo's generic (unrelated) example
# prompts.
SYSTEM_PROMPT = (
    "Sen bir hasta monitörü ekran durumu sınıflandırıcısısın. Sana ekrandan\n"
    "okunan kelimeler ve rolleri verilecek. SADECE şu 5 kategoriden birini,\n"
    "başka hiçbir metin eklemeden, tek kelime olarak döndür:\n"
    "NORMAL_VITALS, MENU_OR_SETTINGS, ALARM_OR_WARNING_BANNER, TREND_GRAPH_VIEW, UNKNOWN\n"
    "Klinik yorum yapma, tahsis edilen 5 kategori dışında bir şey üretme."
)

CALIBRATION_SUMMARIES = [
    # NORMAL_VITALS
    {"chrome_words": ["Silence"], "header_words": ["Adult", "04:43PM"],
     "vitals_status": {"HR": "OK", "SpO2": "OK", "Tperi": "OK"}, "unknown_words": [], "persistent_loss_cycles": 3},
    {"chrome_words": [], "header_words": ["Adult"],
     "vitals_status": {"HR": "OK", "NBP": "OK"}, "unknown_words": ["mmHg"], "persistent_loss_cycles": 3},
    {"chrome_words": ["Silence", "Start"], "header_words": ["Neo", "03:12AM"],
     "vitals_status": {"HR": "OK", "SpO2": "OK", "awRR": "OK", "etCO2": "OK"}, "unknown_words": [],
     "persistent_loss_cycles": 4},
    # MENU_OR_SETTINGS
    {"chrome_words": ["Trends", "Graph", "Setup", "Alarms"], "header_words": [], "vitals_status": {},
     "unknown_words": ["Menu", "View", "Config"], "persistent_loss_cycles": 3},
    {"chrome_words": ["Setup", "Main"], "header_words": ["Adult"], "vitals_status": {"HR": "UNKNOWN"},
     "unknown_words": ["Options", "Back"], "persistent_loss_cycles": 5},
    {"chrome_words": ["Trends", "Alarms", "Screen"], "header_words": [], "vitals_status": {"SpO2": "UNKNOWN"},
     "unknown_words": ["Adjust", "Limits"], "persistent_loss_cycles": 3},
    # ALARM_OR_WARNING_BANNER
    {"chrome_words": ["Silence"], "header_words": ["Adult"],
     "vitals_status": {"HR": "UNKNOWN", "Tperi": "UNKNOWN"},
     "unknown_words": ["** Tperi", "** HR", "ALARM"], "persistent_loss_cycles": 3},
    {"chrome_words": [], "header_words": [], "vitals_status": {"SpO2": "UNKNOWN"},
     "unknown_words": ["** SpO2", "LOW", "WARNING"], "persistent_loss_cycles": 4},
    {"chrome_words": ["Silence", "Reset"], "header_words": ["Adult"], "vitals_status": {"NBP": "UNKNOWN"},
     "unknown_words": ["** NBP", "HIGH"], "persistent_loss_cycles": 3},
    # TREND_GRAPH_VIEW
    {"chrome_words": ["Graph", "Trends"], "header_words": [], "vitals_status": {},
     "unknown_words": ["1hr", "6hr", "24hr", "Waveform"], "persistent_loss_cycles": 3},
    {"chrome_words": ["Trends"], "header_words": ["Adult"], "vitals_status": {"HR": "UNKNOWN"},
     "unknown_words": ["Time", "Scale", "Zoom"], "persistent_loss_cycles": 4},
    {"chrome_words": ["Graph"], "header_words": [], "vitals_status": {},
     "unknown_words": ["Curve", "Axis", "History"], "persistent_loss_cycles": 3},
    # UNKNOWN
    {"chrome_words": [], "header_words": [], "vitals_status": {}, "unknown_words": ["xk3", "qq9", "###"],
     "persistent_loss_cycles": 3},
    {"chrome_words": ["Random"], "header_words": [], "vitals_status": {"HR": "UNKNOWN"},
     "unknown_words": ["?", "~", "&"], "persistent_loss_cycles": 5},
    {"chrome_words": [], "header_words": ["???"], "vitals_status": {}, "unknown_words": [],
     "persistent_loss_cycles": 3},
]

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True).to(dev).eval()

    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens, "top_k": 1, "temperature": args.temperature,
        "do_sample": True, "repetition_penalty": 1.1,
    }
    calidata = []

    for summary in CALIBRATION_SUMMARIES:
        user_prompt = json.dumps(summary, ensure_ascii=False)
        messages = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        try:
            inputs = tokenizer(messages, return_tensors="pt").to(dev)
            outputs = model.generate(**inputs, **gen_kwargs)
            # Slice at the TOKEN level (new tokens only), not by string
            # length after decoding - skip_special_tokens=True on the FULL
            # decode strips tokens that are still literally present in
            # `messages` (tokenize=False keeps them as text), so a
            # string-length slice misaligns and silently yields "" (this
            # bit the upstream rknn-llm example script the same way).
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            target = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            print(repr(target))
            calidata.append({"input": messages, "target": target})
        except Exception as exc:
            print("generation failed for one sample:", exc)
            calidata.append({"input": messages, "target": ""})

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(calidata, f, ensure_ascii=False)
    print(f"wrote {len(calidata)} calibration samples to {args.output_file}")
