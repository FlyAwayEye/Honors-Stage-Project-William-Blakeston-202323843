import os
import csv
import json
import platform
import re
import statistics
import time
from pathlib import Path
import jiwer
import ctranslate2
from faster_whisper import WhisperModel

# 1. Configuration
CT2_MODEL_DIR = Path("models/whisper-small-celtic-ct2")
TEST_DIR = Path("data/test")
METADATA_PATH = TEST_DIR / "metadata.csv"
RESULTS_DIR = Path("results")
LORA_SUMMARY_PATH = RESULTS_DIR / "lora_summary.json"
BEAM_SIZE = 1
CPU_THREADS = max(1, (os.cpu_count() or 4) // 2)  # Avoid hyperthreading contention on CPU


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def categorize_accent(raw_accent: str) -> str:
    raw = raw_accent.lower()
    if "scot" in raw:
        return "Scottish"
    if "ir" in raw:
        return "Irish"
    if "wal" in raw or "welsh" in raw:
        return "Welsh"
    return "Other"


def compute_wer_breakdown(references: list[str], hypotheses: list[str]) -> dict:
    output = jiwer.process_words(references, hypotheses)
    total_ref_words = output.substitutions + output.deletions + output.hits
    return {
        "wer_percent": round(output.wer * 100, 2),
        "substitutions_S": output.substitutions,
        "deletions_D": output.deletions,
        "insertions_I": output.insertions,
        "total_words_N": total_ref_words,
        "hits": output.hits
    }


def get_dir_size_mb(path: Path) -> float:
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total_bytes / (1024 ** 2), 2)


def run_benchmark(device: str, compute_type: str, samples: list[dict]) -> dict:
    print(f"\n--- Benchmarking CTranslate2 on {device.upper()} ({compute_type}, beam_size={BEAM_SIZE}) ---")
    kwargs = {
        "device": device,
        "compute_type": compute_type,
        "local_files_only": True
    }
    if device == "cpu":
        kwargs["cpu_threads"] = CPU_THREADS

    load_start = time.perf_counter()
    model = WhisperModel(str(CT2_MODEL_DIR), **kwargs)
    model_load_s = round(time.perf_counter() - load_start, 2)
    print(f"Model loaded in {model_load_s}s. Running 1 warmup clip...")

    # Warmup pass (excluded from latency stats)
    warmup_path = TEST_DIR / samples[0]["file_name"]
    segs, _ = model.transcribe(
        str(warmup_path),
        language="en",
        task="transcribe",
        beam_size=BEAM_SIZE,
        vad_filter=False,
        condition_on_previous_text=False
    )
    _ = [s.text for s in segs]

    all_refs_norm = []
    all_hyps_norm = []
    accent_buckets = {"Scottish": ([], []), "Irish": ([], []), "Welsh": ([], [])}
    clip_latencies_ms = []
    total_audio_s = 0.0
    total_infer_s = 0.0

    wall_start = time.perf_counter()

    for idx, item in enumerate(samples, start=1):
        wav_path = TEST_DIR / item["file_name"]
        ref_norm = normalize_text(item["sentence"].strip())
        if not ref_norm:
            continue

        duration_s = float(item["duration_s"])
        total_audio_s += duration_s

        t0 = time.perf_counter()
        segments, _ = model.transcribe(
            str(wav_path),
            language="en",
            task="transcribe",
            beam_size=BEAM_SIZE,
            vad_filter=False,
            condition_on_previous_text=False
        )
        # Consume the generator inside the timing window
        hyp_raw = " ".join(seg.text.strip() for seg in segments).strip()
        infer_s = time.perf_counter() - t0

        total_infer_s += infer_s
        clip_latencies_ms.append(infer_s * 1000.0)

        hyp_norm = normalize_text(hyp_raw)
        all_refs_norm.append(ref_norm)
        all_hyps_norm.append(hyp_norm)

        group = categorize_accent(item["accent"])
        if group in accent_buckets:
            accent_buckets[group][0].append(ref_norm)
            accent_buckets[group][1].append(hyp_norm)

        if idx % 100 == 0 or idx == len(samples):
            elapsed = time.perf_counter() - wall_start
            running_rtf = total_infer_s / max(0.001, total_audio_s)
            eta_s = (elapsed / idx) * (len(samples) - idx)
            print(
                f"[{device.upper()}] Processed {idx}/{len(samples)} clips | "
                f"Avg Latency: {statistics.mean(clip_latencies_ms):.0f} ms | "
                f"RTF: {running_rtf:.3f} | Elapsed: {elapsed:.1f}s (ETA: {eta_s:.0f}s)"
            )

    sorted_lat = sorted(clip_latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))
    rtf = total_infer_s / max(0.001, total_audio_s)

    overall_wer = compute_wer_breakdown(all_refs_norm, all_hyps_norm)
    accent_wer = {
        group: {"clip_count": len(refs), **compute_wer_breakdown(refs, hyps)}
        for group, (refs, hyps) in accent_buckets.items()
        if refs
    }

    return {
        "device": device,
        "compute_type": compute_type,
        "cpu_threads": CPU_THREADS if device == "cpu" else None,
        "beam_size": BEAM_SIZE,
        "model_load_seconds": model_load_s,
        "clips_evaluated": len(all_refs_norm),
        "total_audio_seconds": round(total_audio_s, 2),
        "total_inference_seconds": round(total_infer_s, 2),
        "real_time_factor_rtf": round(rtf, 4),
        "speedup_vs_realtime_x": round(1.0 / max(1e-6, rtf), 2),
        "mean_clip_latency_ms": round(statistics.mean(clip_latencies_ms), 1),
        "median_clip_latency_ms": round(statistics.median(clip_latencies_ms), 1),
        "p95_clip_latency_ms": round(sorted_lat[p95_idx], 1),
        "overall_normalized": overall_wer,
        "by_accent_normalized": accent_wer
    }


def main():
    if not CT2_MODEL_DIR.exists():
        raise FileNotFoundError(f"Cannot find {CT2_MODEL_DIR}. Run export_ct2.py first.")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Cannot find {METADATA_PATH}.")

    RESULTS_DIR.mkdir(exist_ok=True)

    with open(METADATA_PATH, mode="r", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))

    report = {
        "model_dir": str(CT2_MODEL_DIR),
        "model_size_mb": get_dir_size_mb(CT2_MODEL_DIR),
        "system_platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_cores": os.cpu_count(),
        "benchmarks": {}
    }

    # 1. Primary Benchmark: CPU INT8 (target deployment mode for laptop viva)
    cpu_result = run_benchmark("cpu", "int8", samples)
    report["benchmarks"]["cpu_int8"] = cpu_result

    # 2. Optional Benchmark: CUDA FP16 (runs automatically if RTX 3060 + CUDA DLLs are available)
    if ctranslate2.get_cuda_device_count() > 0:
        try:
            cuda_result = run_benchmark("cuda", "float16", samples)
            report["benchmarks"]["cuda_float16"] = cuda_result
        except Exception as e:
            print(f"\n[Note] Skipped optional CUDA benchmark ({e}). CPU INT8 benchmark succeeded.")

    # Compare against PyTorch FP16 LoRA WER if available
    pytorch_wer = None
    if LORA_SUMMARY_PATH.exists():
        with open(LORA_SUMMARY_PATH, mode="r", encoding="utf-8") as f:
            pytorch_wer = json.load(f)["overall_normalized"]["wer_percent"]
        report["pytorch_fp16_lora_wer_percent"] = pytorch_wer

    out_path = RESULTS_DIR / "ct2_benchmark.json"
    with open(out_path, mode="w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 68)
    print(f"CTRANSLATE2 DEPLOYMENT BENCHMARK ({report['model_size_mb']} MB on disk)")
    print("=" * 68)
    for key, res in report["benchmarks"].items():
        print(f"Backend          : {res['device'].upper()} ({res['compute_type']})")
        print(f"  - Normalized WER : {res['overall_normalized']['wer_percent']}%"
              + (f" (PyTorch FP16 LoRA was {pytorch_wer}%)" if pytorch_wer is not None else ""))
        print(f"  - Real-Time Fac. : {res['real_time_factor_rtf']} ({res['speedup_vs_realtime_x']}x faster than real time)")
        print(f"  - Mean / Med Lat : {res['mean_clip_latency_ms']} ms / {res['median_clip_latency_ms']} ms")
        print(f"  - P95 Latency    : {res['p95_clip_latency_ms']} ms")
        print(f"  - Total Time     : {res['total_inference_seconds']}s for {res['total_audio_seconds']}s of audio")
        for group, stats in res["by_accent_normalized"].items():
            print(f"    * {group:<10} : {stats['wer_percent']}% WER")
        print("-" * 68)
    print(f"Saved benchmark report to: {out_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()