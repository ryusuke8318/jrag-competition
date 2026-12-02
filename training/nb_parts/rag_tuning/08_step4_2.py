# [step4.2 reranker]
class Reranker:
    # Qwen3-Reranker の公式の書式。質問と文書を渡し、次の語が "yes" になる確率をスコアにする
    QWEN3_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
                    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, spec):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        self.spec, self.device = spec, pick_device()
        self.fp32 = self.device == "cpu"
        dtype = torch.float32 if self.fp32 else torch.float16
        if spec["kind"] == "qwen3":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"], padding_side="left")
            self.model = AutoModelForCausalLM.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
            self.no_yes = [self.tokenizer.convert_tokens_to_ids(t) for t in ("no", "yes")]
            self.prefix = self.tokenizer.encode(self.QWEN3_PREFIX, add_special_tokens=False)
            self.suffix = self.tokenizer.encode(self.QWEN3_SUFFIX, add_special_tokens=False)
        elif spec["kind"] == "cross_encoder":
            self.tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
            self.model = AutoModelForSequenceClassification.from_pretrained(
                spec["model"], revision=spec["revision"], dtype=dtype).to(self.device).eval()
        else:
            raise ValueError("RERANKER の kind が不明である: %r" % spec["kind"])

    def _tokenize(self, query, batch):
        if self.spec["kind"] == "qwen3":
            texts = ["<Instruct>: %s\n<Query>: %s\n<Document>: %s" % (self.spec["instruction"], query, p) for p in batch]
            enc = self.tokenizer(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                                 max_length=self.spec["max_length"] - len(self.prefix) - len(self.suffix))
            enc["input_ids"] = [self.prefix + ids + self.suffix for ids in enc["input_ids"]]
            return self.tokenizer.pad(enc, padding=True, return_tensors="pt").to(self.device)
        return self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                              max_length=self.spec["max_length"], return_tensors="pt").to(self.device)

    def _forward(self, tok):
        if self.spec["kind"] == "qwen3":
            # 最後の位置の "no" と "yes" の logits だけを使う（全位置の語彙 logits は計算しない）
            logits = self.model(**tok, logits_to_keep=1).logits[:, -1, self.no_yes].float()
            return logits, torch.softmax(logits, dim=1)[:, 1]
        logits = self.model(**tok).logits.float()
        return logits, logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]

    @torch.inference_mode()
    def score(self, query, passages):
        scores = []
        for i in range(0, len(passages), self.spec["batch_size"]):
            tok = self._tokenize(query, passages[i:i + self.spec["batch_size"]])
            logits, col = self._forward(tok)
            if not torch.isfinite(logits).all() and not self.fp32:
                self.model.float()
                self.fp32 = True
                logits, col = self._forward(tok)
            scores.extend(col.cpu().tolist())
        return scores


