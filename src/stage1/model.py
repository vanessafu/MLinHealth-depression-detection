"""LLM + LoRA scorer: logits of tokens "0".."3" at the last position (no new output layer)."""
from __future__ import annotations

import torch

from ..config import Cfg


class ItemScorer:
    def __init__(self, cfg: Cfg, device: str, with_lora: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        mc = cfg.stage1.model
        self.cfg, self.device = cfg, device
        tok = AutoTokenizer.from_pretrained(mc.base)
        tok.padding_side = "left"        # 最后一个位置就是 "Score:" 之后
        tok.truncation_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tok = tok

        kw = {"torch_dtype": getattr(torch, mc.dtype), "attn_implementation": mc.attn_implementation}
        if mc.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=getattr(torch, mc.dtype))
            kw["device_map"] = {"": device}
        model = AutoModelForCausalLM.from_pretrained(mc.base, **kw)
        if not mc.load_in_4bit:
            model = model.to(device)

        if with_lora:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if mc.load_in_4bit:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=mc.gradient_checkpointing)
            lc = mc.lora
            model = get_peft_model(model, LoraConfig(
                r=lc.r, lora_alpha=lc.alpha, lora_dropout=lc.dropout,
                target_modules=list(lc.target_modules), task_type="CAUSAL_LM"))
            if mc.gradient_checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            model.print_trainable_parameters()
        self.model = model

        ids = [tok.encode(t, add_special_tokens=False) for t in mc.score_tokens]
        assert all(len(i) == 1 for i in ids), f"score tokens must be single tokens, got {ids}"
        self.score_ids = torch.tensor([i[0] for i in ids], device=device)

    # ---- text -> model input ----
    def format(self, prompt: str) -> str:
        if self.cfg.stage1.model.use_chat_template and self.tok.chat_template:
            return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        return prompt + " "

    def encode(self, prompts: list[str]) -> dict:
        texts = [self.format(p) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.cfg.stage1.model.max_length, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    # ---- forward ----
    def _parts(self):
        base = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        return base.get_decoder(), base.get_output_embeddings()

    def score_logits(self, prompts: list[str]) -> torch.Tensor:
        """[len(prompts), 4] logits z_ik. Only the 4 lm_head rows are computed (saves memory)."""
        enc = self.encode(prompts)
        decoder, head = self._parts()
        hidden = decoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        last = hidden[:, -1, :]
        w = head.weight[self.score_ids]                      # [4, H]
        z = last.to(w.dtype) @ w.T
        if getattr(head, "bias", None) is not None:
            z = z + head.bias[self.score_ids]
        return z.float()

    def _independent_hidden(self, decoder, prefix: list[int], labels: list[str]) -> torch.Tensor:
        """whole.readout=independent：一次前向读 8 题，但每个标签块只看得到前缀（聊天模板 + 转写）和它自己，
        位置编号都从前缀末尾接着算 -> 等价于每题单独一条 "前缀 + Item k score: " 序列。
        joint 写法里第 k 题前面是 k-1 个"score: 后直接换行"的空答案，模型在后几题的读出位置上几乎只想输出换行。
        必须显式给 4D 掩码：只给 position_ids 时 transformers 会当成打包序列，标签块就看不到前缀了。返回 [8, H]。"""
        L = len(prefix)
        ids, pos_ids, pos, spans = list(prefix), list(range(L)), [], []
        for lab in labels:
            b = self.tok.encode(lab.lstrip("\n"), add_special_tokens=False)
            s = len(ids)
            ids += b
            pos_ids += range(L, L + len(b))
            spans.append((s, len(ids)))
            pos.append(len(ids) - 1)
        mask = torch.ones(len(ids), len(ids), dtype=torch.bool, device=self.device).tril()
        for s, e in spans:
            mask[s:e, L:s] = False                                   # 看不到前面别的标签块
        x = torch.tensor([ids], device=self.device)
        p = torch.tensor([pos_ids], device=self.device)
        return decoder(input_ids=x, position_ids=p, attention_mask=mask[None, None]).last_hidden_state[0, pos]

    def score_whole(self, entries: list[tuple[str, list[str]]]) -> torch.Tensor:
        """stage1.context=whole：每个 (user 内容, 读出标签) 一条序列，返回 [len(entries), 8, 4] logits。
        序列 = 聊天模板(user) + 标签1 + 标签2 + …；在每个标签最后一个 token 处读 "0".."3" 的 logits。"""
        decoder, head = self._parts()
        w = head.weight[self.score_ids]
        out = []
        for user, labels in entries:                         # 长度差很多，一条一条算（不 padding）
            ids = list(self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=True,
                                                    add_generation_prompt=True, enable_thinking=False))
            if self.cfg.stage1.whole.get("readout", "joint") == "independent":
                h = self._independent_hidden(decoder, ids, labels)                  # [8, H]
            else:
                pos = []
                for lab in labels:
                    ids += self.tok.encode(lab, add_special_tokens=False)
                    pos.append(len(ids) - 1)
                x = torch.tensor([ids], device=self.device)
                h = decoder(input_ids=x).last_hidden_state[0, pos]                  # [8, H]
            z = h.to(w.dtype) @ w.T
            if getattr(head, "bias", None) is not None:
                z = z + head.bias[self.score_ids]
            out.append(z.float())
        return torch.stack(out)

    def score_batch(self, batch: list[dict]) -> torch.Tensor:
        """一批 session -> [B, 8, 4] logits（逐题检索 / 整场访谈两种输入）。"""
        if "whole" in batch[0]:
            return self.score_whole([b["whole"] for b in batch])
        prompts = [p for b in batch for p in b["prompts"]]
        return self.score_logits(prompts).view(len(batch), len(batch[0]["prompts"]), -1)

    # ---- LoRA state ----
    def lora_state(self) -> dict:
        from peft import get_peft_model_state_dict

        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()}

    def load_lora_state(self, state: dict) -> None:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(self.model, state)
