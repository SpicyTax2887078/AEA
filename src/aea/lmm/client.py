"""Offline Qwen2-VL inference with recorded fallback and deterministic mock."""

import gc
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from aea.config import LMMConfig

LOGGER = logging.getLogger(__name__)
MODELS = {"qwen2-vl-7b":"Qwen/Qwen2-VL-7B-Instruct", "qwen2-vl-2b":"Qwen/Qwen2-VL-2B-Instruct"}


class QwenVLClient:
    def __init__(self, config: LMMConfig, device: str = "cpu", log_path: Path | None = None):
        if config.backend not in {*MODELS, "mock"}:
            raise ValueError(f"Unexpected LMM backend: {config.backend}")
        self.config, self.device, self.log_path = config, device, log_path
        self.backend, self.model, self.processor = config.backend, None, None
        self.failures = []
        if config.hf_home:
            os.environ["HF_HOME"] = str(Path(config.hf_home).expanduser())
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def _degrade(self, error):
        message = f"{self.backend}: {type(error).__name__}: {error}"
        self.failures.append(message)
        LOGGER.warning("Offline LMM failure: %s", message)
        if not self.config.fallback:
            raise RuntimeError(message) from error
        self.backend = "qwen2-vl-2b" if self.backend == "qwen2-vl-7b" else "mock"
        self.model, self.processor = None, None
        gc.collect()
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load(self):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        cache_dir = str(Path(self.config.hf_home).expanduser()/"hub") if self.config.hf_home else None
        common = {"local_files_only": True, "cache_dir": cache_dir}
        dtype = torch.bfloat16 if self.device.startswith("cuda") and torch.cuda.is_bf16_supported() else (
            torch.float16 if self.device.startswith("cuda") else torch.float32)
        self.processor = AutoProcessor.from_pretrained(MODELS[self.backend], **common)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODELS[self.backend], **common, torch_dtype=dtype, device_map={"":self.device}).eval()

    def _mock(self, messages):
        text = messages[-1]["content"][-1]["text"]
        data = json.loads(text.split("\nINPUT_JSON\n", 1)[1])
        evidence = data.get("evidence", {})
        i = evidence.get("region_id", -1)
        score = evidence.get("scores", {}).get("unknown", .5)
        rows = [("new", score, ["compare_spectra","search_spectral_library","label"], None),
                ("known", 1-score, ["compare_spectra","label"], None),
                ("shift", .40 if score > .4 else .20, ["test_counterfactual","relation"], "illumination"),
                ("mixture", .32, ["test_mixture","inspect_neighbors"], None),
                ("unresolved", .15, ["inspect_region"], None)]
        return json.dumps([{"region_id":i,"hypothesis_type":kind,"confidence":confidence,
                            "candidate_name":None,"rationale":"deterministic mock planning proposal",
                            "suggested_tools":tools,"factor":factor,
                            "class_id":evidence.get("scores", {}).get("known_candidate") if kind=="shift" else None}
                           for kind,confidence,tools,factor in rows])

    def generate(self, messages, max_new_tokens=None, temperature=None):
        start = perf_counter()
        while self.backend != "mock":
            try:
                import torch
                from qwen_vl_utils import process_vision_info

                if self.model is None:
                    self._load()
                prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                images, video = process_vision_info(messages)
                inputs = self.processor(text=[prompt], images=images, videos=video, return_tensors="pt").to(self.device)
                temp = self.config.temperature if temperature is None else temperature
                gen = {"max_new_tokens":max_new_tokens or self.config.max_new_tokens, "do_sample":temp > 0}
                if temp > 0:
                    gen["temperature"] = temp
                with torch.inference_mode():
                    ids = self.model.generate(**inputs, **gen)[0, inputs.input_ids.shape[1]:]
                result = self.processor.decode(ids, skip_special_tokens=True)
                break
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self._degrade(error)
        else:
            result = self._mock(messages)
        if self.log_path is not None:
            safe_messages = [{**msg, "content": [{**entry, "image": list(entry["image"].size)}
                              if entry["type"]=="image" else entry for entry in msg["content"]]}
                             for msg in messages]
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"backend":self.backend,"elapsed_seconds":perf_counter()-start,
                                         "messages":safe_messages,"response":result}, ensure_ascii=False)+"\n")
        return result
