from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # --- GCP (fill these two) ---
    project_id: str = ""
    bucket: str = ""                     # empty = auto-create private "<project_id>-mimic-ckpt"
    bucket_location: str = "US"
    gcs_prefix: str = "discharge-bangla"
    run_name: str = "main"               # same name = resume; change model/prompt -> new run_name
    local_store: str = ""                # tests only: local folder instead of GCS
    note_dataset: str = ""               # empty = auto-detect
    note_candidates: list = field(default_factory=lambda: ["mimiciv_note", "mimiciv_v2_2_note", "mimiciv_note_v2_2"])

    # --- data: None = FULL corpus (every eligible discharge summary), processed shard by shard ---
    n_notes: int | None = None           # set e.g. 1000 for a quick sample run
    num_shards: int = 64                 # full corpus is split into this many shards (~5k notes each)
    min_chars: int = 1500
    max_chars: int = 30000
    seed: int = 42

    # --- LLM (runs locally on the Kaggle GPUs; no external API) ---
    model_id: str = "Qwen/Qwen3-4B"      # 4B fits one T4 -> 2 parallel copies on 2xT4 (~4x faster than 8B split)
                                         # higher quality but slow: "Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct"
    backend: str = "hf"                  # hf (works on Kaggle's Python 3.13) | vllm | auto
    max_model_len: int = 8192
    max_new_tokens: int = 700           # 4 short Bangla sections (medicine list is written by code)
    temperature: float = 0.2
    top_p: float = 0.9
    gpu_memory_utilization: float = 0.90
    hf_batch_size: int = 16              # per GPU upper limit; the real batch also obeys the token budget
    hf_token_budget: int = 0             # 0 = auto from free GPU memory (prompt+new tokens in flight per GPU)
    allow_hf_fallback: bool = False      # HF transformers is ~5-10x slower; fail loudly instead of silently crawling
    hf_token_secret: str = "HF_TOKEN"    # Kaggle secret name (only needed for gated models e.g. Llama)

    # --- input building ---
    course_chars: int = 3000             # max chars of Brief Hospital Course kept
    input_chars: int = 9000              # overall cap before token fitting (shorter prompts = bigger batches)

    # --- hallucination control ---
    repair: bool = True                  # second pass if medicines are missing / invented
    repair_min_unsupported_terms: int = 3   # a few unmatched English words alone don't trigger a (costly) repair
    min_bangla_ratio: float = 0.55

    # --- run control ---
    chunk_size: int = 32                 # each chunk is checkpointed; first pass saved separately (crash-safe)
    max_runtime_hours: float = 11.3      # stop cleanly before Kaggle's 12 h limit, then re-run to continue
    human_eval_n: int = 50
    demo: bool = False                   # True = run on examples/synthetic_discharge.txt, no BigQuery
    work_dir: str = "/kaggle/working/discharge_bangla"   # aggregate metrics + figures only
    private_dir: str = "/tmp/discharge_bangla_private"   # notes + generated text (patient-level)
    cleanup_private: bool = True
    debug_stop_after_chunks: int | None = None   # tests: simulate a session dying

    def to_dict(self):
        return asdict(self)
