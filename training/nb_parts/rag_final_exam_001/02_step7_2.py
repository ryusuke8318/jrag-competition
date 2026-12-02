# [step7.2 generator] 編集不要

# [step7.1 generation-config] の生成設定を、検索設定とは別に保存する。
write_json(os.path.join(RUN_DIR, "generation_config.json"), {
    "generator": GENERATOR, "seed": SEED, "batch_size": GEN_BATCH_SIZE,
})


def answer_schema(contexts):
    # 出力を {"answer": 文字列, "chunk_id": 渡した資料の chunk_id か null} の JSON に制約する
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "chunk_id": {"enum": [c["chunk_id"] for c in contexts] + [None]},
        },
        "required": ["answer", "chunk_id"],
        "additionalProperties": False,
    }


def parse_answer(raw):
    # 生成モデルの出力から (answer, chunk_id) を取り出す。読み取れないものは None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        # max_new_tokens に達して JSON が途中で切れた場合: answer を書けたところまで取り出す
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():   # "123" のような数字だけの文字列は整数に直す
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


class VLLMGenerator:
    def __init__(self, spec):
        self.spec = spec
        import contextlib, importlib
        try:
            m = importlib.import_module("vllm.utils.system_utils")
            if hasattr(m, "suppress_stdout"):
                m.suppress_stdout = contextlib.nullcontext
        except ImportError:
            pass
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if spec["text_only"] else {}
        self.llm = LLM(model=spec["model"], revision=spec["revision"], dtype=spec["dtype"],
                       max_model_len=spec["max_model_len"], gpu_memory_utilization=spec["gpu_memory_utilization"],
                       enforce_eager=spec["enforce_eager"], seed=SEED, **extra)
        self.sampling = dict(max_tokens=spec["max_new_tokens"], seed=SEED, **{k: spec[k] for k in (
            "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")})
        self.SamplingParams, self.StructuredOutputsParams = SamplingParams, StructuredOutputsParams

    def generate(self, prompts, schemas):
        # schemas: プロンプトごとの JSON スキーマ
        params = [self.SamplingParams(
            **self.sampling, structured_outputs=self.StructuredOutputsParams(json=s) if self.spec["use_structured_outputs"] else None)
            for s in schemas]
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        outs = self.llm.chat(conversations, params, use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": self.spec["enable_thinking"]})
        return [o.outputs[0].text for o in outs]


# 検索とリランクが終わったので、リランカーと BM25 を解放してから vLLM を起動する。
reranker = None
bm25 = None
free_gpu()
t0 = time.time()
generator = VLLMGenerator(GENERATOR)
print("[generator] %s (%.0f s)" % (GENERATOR["model"], time.time() - t0))
