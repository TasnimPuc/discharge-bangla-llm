"""Local LLM backends (vLLM preferred, HF transformers fallback). No external API calls."""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def _hf_login(secret_name: str):
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret(secret_name)
    except Exception:
        tok = os.environ.get(secret_name)
    if tok:
        os.environ["HF_TOKEN"] = tok
        log.info("HF token loaded from secret '%s'", secret_name)


def _n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


class Generator:
    def __init__(self, cfg):
        self.cfg = cfg
        _hf_login(cfg.hf_token_secret)
        self.backend = None
        if cfg.backend in ("auto", "vllm"):
            try:
                self._init_vllm()
                self.backend = "vllm"
            except Exception as e:
                if cfg.backend == "vllm" or not cfg.allow_hf_fallback:
                    raise RuntimeError(
                        f"vLLM could not start ({type(e).__name__}: {str(e)[:500]}).\n"
                        "HF transformers would work but is ~5-10x slower on 2xT4. Fix vLLM (see pre-flight cell), "
                        "or set Config(backend='hf') / allow_hf_fallback=True to accept the slow path.") from e
                log.warning("vLLM unavailable (%s: %s) -> using HF transformers", type(e).__name__, str(e)[:300])
                self._free()
        if self.backend is None:
            self._init_hf()
            self.backend = "hf"
        log.info("LLM backend=%s model=%s gpus=%d", self.backend, cfg.model_id, _n_gpus())

    def _free(self):
        import gc
        self.llm = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------- shared ----------
    def prompt(self, msgs) -> str:
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def budget(self) -> int:
        return self.cfg.max_model_len - self.cfg.max_new_tokens - 16

    def generate(self, list_of_msgs, prefix: str = "") -> list[str]:
        """prefix is written at the start of the answer (e.g. the first heading) to lock the output format."""
        prompts = [self.prompt(m) + prefix for m in list_of_msgs]
        outs = self._gen_vllm(prompts) if self.backend == "vllm" else self._gen_hf(prompts)
        return [prefix + o for o in outs]

    # ---------- vLLM ----------
    def _init_vllm(self):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        from vllm import LLM, SamplingParams
        n = max(_n_gpus(), 1)
        tp = 2 if n >= 2 else 1
        self.llm = LLM(model=self.cfg.model_id, tensor_parallel_size=tp, dtype="half",
                       max_model_len=self.cfg.max_model_len, gpu_memory_utilization=self.cfg.gpu_memory_utilization,
                       seed=self.cfg.seed, enforce_eager=False, disable_log_stats=True)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                                 max_tokens=self.cfg.max_new_tokens, repetition_penalty=1.05, seed=self.cfg.seed)

    def _gen_vllm(self, prompts):
        outs = self.llm.generate(prompts, self.sp, use_tqdm=True)
        return [o.outputs[0].text for o in outs]

    # ---------- HF transformers ----------
    def _init_hf(self):
        """One full model copy per GPU when it fits (data parallel: both T4s work at the same time),
        otherwise one model split across GPUs (pipeline: GPUs take turns -> slow)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.cfg.model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        def load(**kw):
            try:
                return AutoModelForCausalLM.from_pretrained(self.cfg.model_id, dtype=torch.float16,
                                                            attn_implementation="sdpa", **kw)
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(self.cfg.model_id, torch_dtype=torch.float16,
                                                            attn_implementation="sdpa", **kw)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        n = torch.cuda.device_count()
        gb = _model_gb(self.cfg.model_id)
        free = [torch.cuda.mem_get_info(i)[0] / 1e9 for i in range(n)]
        total = [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(n)]
        log.info("GPU free memory before loading: %s GB (of %s)", [round(f, 1) for f in free], [round(t, 1) for t in total])
        if n and min(free) < 0.8 * min(total):
            raise RuntimeError(
                f"A GPU is still holding {max(t - f for t, f in zip(total, free)):.1f} GB from a previous run in this "
                "session (a crashed/stopped cell keeps its model alive). Run -> Restart session, then Run All.")
        if n >= 2 and gb and gb < 0.6 * min(free):
            # load straight onto each GPU (no CPU copy, no fp32 detour)
            self.models = [load(device_map={"": i}).eval() for i in range(n)]
            log.info("HF: %d replicas of a %.1f GB model (one per GPU, run in parallel)", n, gb)
        else:
            self.models = [load(device_map="auto").eval()]
            log.info("HF: one %.1f GB model split over %d GPU(s)", gb or float("nan"), n)
        for i, m in enumerate(self.models):
            log.info("  model %d: dtype %s, device %s", i, next(m.parameters()).dtype, next(m.parameters()).device)
        self.model = self.models[0]
        self.bs = [self.cfg.hf_batch_size] * len(self.models)
        self.ok_streak = [0] * len(self.models)
        self.tb = [self._token_budget(m) for m in self.models]

    def _token_budget(self, model) -> int:
        """Max (prompt + new) tokens in flight per GPU, from free memory and the KV-cache size per token.
        Batches are sized from this, so a long batch never runs out of memory (OOM on T4 can corrupt CUDA)."""
        import torch
        if self.cfg.hf_token_budget:
            return int(self.cfg.hf_token_budget)
        c = model.config
        heads = getattr(c, "num_attention_heads", 32)
        hd = getattr(c, "head_dim", None) or c.hidden_size // heads
        kv = 2 * c.num_hidden_layers * getattr(c, "num_key_value_heads", heads) * hd * 2          # bytes per token (fp16)
        free = torch.cuda.mem_get_info(next(model.parameters()).device)[0]
        tb = int(max(free - 1.5e9, 0.5e9) / kv * 0.8)                  # headroom for activations / sampling
        log.info("GPU %s: %.1f GB free -> token budget %d (KV %.2f MB/token)", next(model.parameters()).device,
                 free / 1e9, tb, kv / 1e6)
        return tb

    def _gen_one(self, r, prompts, idx_all, res, stats):
        import time

        import torch
        model, s = self.models[r], 0
        dev = next(model.parameters()).device
        while s < len(idx_all):
            longest = self.plen[idx_all[s]]                              # sorted longest first
            fit = max(1, self.tb[r] // (longest + self.cfg.max_new_tokens))
            idx = idx_all[s:s + min(self.bs[r], fit)]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            n_in = enc["input_ids"].shape[1]
            try:
                with torch.inference_mode():
                    gen = model.generate(**enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=True,
                                         temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                                         repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                del enc
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                self.bs[r] = max(1, len(idx) // 2)
                self.tb[r] = int(self.tb[r] * 0.75)                      # remember: this GPU needs smaller batches
                self.ok_streak[r] = 0
                log.warning("GPU %d OOM -> batch %d, token budget %d", r, self.bs[r], self.tb[r])
                continue
            del enc
            self.ok_streak[r] += 1
            if self.bs[r] < self.cfg.hf_batch_size and self.ok_streak[r] >= 3:      # prompts get shorter -> grow back
                self.bs[r] = min(self.cfg.hf_batch_size, self.bs[r] * 2)
                self.ok_streak[r] = 0
            new = gen[:, n_in:]
            for j, i in enumerate(idx):
                res[i] = self.tok.decode(new[j], skip_special_tokens=True)
            del gen
            stats["tok"] += int((new != self.tok.pad_token_id).sum())
            stats["done"] += len(idx)
            s += len(idx)
            log.info("generated %d/%d | %.0f new tokens/s (all GPUs) | gpu%d batch %d (prompt %d tok)", stats["done"],
                     stats["n"], stats["tok"] / (time.time() - stats["t0"]), r, len(idx), n_in)

    def _gen_hf(self, prompts):
        import threading
        import time
        # longest first: an OOM (-> smaller batch) happens early, later shorter prompts let the batch grow back
        self.plen = [len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -self.plen[i])
        k = len(self.models)
        parts = [order[r::k] for r in range(k)]                              # interleave -> balanced lengths
        res, stats = [None] * len(prompts), {"tok": 0, "done": 0, "n": len(prompts), "t0": time.time()}
        errs = []

        def work(r):
            try:
                self._gen_one(r, prompts, parts[r], res, stats)
            except Exception as e:
                errs.append(e)
        th = [threading.Thread(target=work, args=(r,)) for r in range(k)]
        [t.start() for t in th]
        [t.join() for t in th]
        if errs:
            raise errs[0]
        return res


def _model_gb(model_id) -> float | None:
    """fp16 size from the safetensors metadata on the Hub (no download)."""
    try:
        from huggingface_hub import get_safetensors_metadata
        m = get_safetensors_metadata(model_id)
        return sum(m.parameter_count.values()) * 2 / 1e9
    except Exception:
        return None
