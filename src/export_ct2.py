import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import shutil
import time
from pathlib import Path
from transformers import AutoTokenizer, WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel
from ctranslate2.converters import TransformersConverter
from faster_whisper import WhisperModel

# 1. Configuration
MODEL_ID = "openai/whisper-small"
LORA_DIR = Path("models/whisper-small-lora")
MERGED_TMP_DIR = Path("models/whisper-small-merged-tmp")
CT2_OUTPUT_DIR = Path("models/whisper-small-celtic-ct2")
SAMPLE_TEST_CLIP = Path("data/test/clips/test_000000.wav")


def get_dir_size_mb(path: Path) -> float:
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 ** 2), 2)


def main():
    if not LORA_DIR.exists():
        raise FileNotFoundError(f"Cannot find LoRA weights at {LORA_DIR}. Run train_lora.py first.")

    start_time = time.time()

    # Clean previous temporary or exported folders
    if MERGED_TMP_DIR.exists():
        shutil.rmtree(MERGED_TMP_DIR)
    if CT2_OUTPUT_DIR.exists():
        shutil.rmtree(CT2_OUTPUT_DIR)

    try:
        print(f"1/4 Loading base '{MODEL_ID}' + LoRA adapters from '{LORA_DIR}' on CPU...")
        base_model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
        peft_model = PeftModel.from_pretrained(base_model, str(LORA_DIR))
        merged_model = peft_model.merge_and_unload()

        print(f"2/4 Saving temporary merged Hugging Face checkpoint to '{MERGED_TMP_DIR}'...")
        MERGED_TMP_DIR.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(MERGED_TMP_DIR))

        # Save processor + fast tokenizer so tokenizer.json & preprocessor_config.json are guaranteed present
        processor = WhisperProcessor.from_pretrained(str(LORA_DIR))
        processor.save_pretrained(str(MERGED_TMP_DIR))
        fast_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
        fast_tokenizer.save_pretrained(str(MERGED_TMP_DIR))

        # Free memory before CTranslate2 conversion
        del merged_model, peft_model, base_model

        copy_files = [
            fname for fname in ["tokenizer.json", "preprocessor_config.json"]
            if (MERGED_TMP_DIR / fname).exists()
        ]
        print(f"3/4 Converting to CTranslate2 format at '{CT2_OUTPUT_DIR}' (copying {copy_files})...")
        converter = TransformersConverter(
            model_name_or_path=str(MERGED_TMP_DIR),
            copy_files=copy_files
        )
        converter.convert(
            output_dir=str(CT2_OUTPUT_DIR),
            quantization="float16",
            force=True
        )
    finally:
        if MERGED_TMP_DIR.exists():
            shutil.rmtree(MERGED_TMP_DIR)

    export_size_mb = get_dir_size_mb(CT2_OUTPUT_DIR)
    elapsed = round(time.time() - start_time, 2)
    print(f"4/4 Export complete in {elapsed}s! Portable model size: {export_size_mb} MB")

    # Offline CPU INT8 smoke test to guarantee laptop viva portability
    print("\nRunning offline CPU (int8) smoke test...")
    ct2_model = WhisperModel(
        str(CT2_OUTPUT_DIR),
        device="cpu",
        compute_type="int8",
        local_files_only=True
    )

    if SAMPLE_TEST_CLIP.exists():
        t0 = time.perf_counter()
        segments, _ = ct2_model.transcribe(
            str(SAMPLE_TEST_CLIP),
            language="en",
            task="transcribe",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        print(f"Smoke Test Clip    : {SAMPLE_TEST_CLIP}")
        print(f"Offline Transcript : \"{transcript}\"")
        print(f"Inference Latency  : {latency_ms} ms")
    else:
        print("Offline model loaded cleanly (sample clip not found for transcription check).")


if __name__ == "__main__":
    main()