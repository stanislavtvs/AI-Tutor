"""SFT Qwen3.5-0.8B для ИИ-репетитора: LoRA или полное дообучение языковой части.

Особенности:
  * промпт строится официальным chat template модели (enable_thinking=False) — ровно так же,
    как его строит llama-server при инференсе; loss считается только по ответу ассистента
    (JSON + <|im_end|>), промпт замаскирован (-100);
  * модель грузится как Qwen3_5ForConditionalGeneration (с vision-частью), чтобы после слияния
    LoRA сохранить чекпойнт в исходном формате и конвертировать его тем же convert_hf_to_gguf.py,
    что и базовую модель организатора; обучается только языковая часть;
  * T4 не поддерживает bf16 → веса fp32 + autocast fp16; на Ampere+ — bf16;
  * checkpoint/resume через HF Trainer (--resume), лучший чекпойнт по eval loss.

Пример:
  python -m training.train_sft --data-dir data/sft --out runs/lora_r16 --mode lora --rank 16 --alpha 32 \
      --lr 2e-4 --epochs 3
  python -m training.train_sft ... --max-steps 5      # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--train-file", default="train.jsonl")
    ap.add_argument("--eval-file", default="val_iid.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bsz", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--freeze-embeddings", action="store_true", default=True)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-dir", default=None, help="каталог промежуточных чекпойнтов (по умолчанию OUT/checkpoints)")
    ap.add_argument("--time-budget-min", type=float, default=0,
                    help="мягкая остановка обучения по времени (0 — без ограничения)")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    ap.add_argument("--dry-run", action="store_true",
                    help="проверка кода без обучения: eval на 2 примерах и один forward/backward, без шага оптимизатора")
    return ap.parse_args()


def build_examples(path: Path, tok, max_len: int) -> tuple[list[dict], dict]:
    exs, too_long, lens = [], 0, []
    end = "<|im_end|>"
    for line in path.open(encoding="utf-8"):
        msgs = json.loads(line)["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(msgs[-1]["content"] + end, add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        lens.append(len(ids))
        if len(ids) > max_len:
            too_long += 1   # не обрезаем JSON: такой пример пропускаем
            continue
        exs.append({"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids})
    stats = {"n": len(exs), "too_long": too_long, "max_len": max(lens) if lens else 0,
             "mean_len": sum(lens) / max(1, len(lens))}
    return exs, stats


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def core_model(model):
    """Qwen3_5ForConditionalGeneration под обёртками PEFT/DDP."""
    m = getattr(model, "module", model)            # DDP / accelerate
    if hasattr(m, "get_base_model"):               # PEFT
        m = m.get_base_model()
    if "lm_head" not in dict(m.named_children()):
        raise RuntimeError(f"lm_head not found in {type(m).__name__}")
    return m


def target_only_loss(model, inputs, num_items_in_batch=None):
    """CE только по позициям ответа: логиты по словарю 248k считаются для ~126 токенов, а не для всех ~315.
    На T4 это главный потребитель памяти (полные логиты батча — несколько ГБ)."""
    labels = inputs["labels"]
    core = core_model(model)
    hidden = core.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        use_cache=False).last_hidden_state
    y = labels[:, 1:]
    mask = y != -100
    h = hidden[:, :-1][mask]
    logits = core.lm_head(h).float()
    loss = torch.nn.functional.cross_entropy(logits, y[mask], reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else mask.sum()
    return loss / denom


def main():
    args = parse_args()
    from transformers import (AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)

    set_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cuda = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability(0) if cuda else (0, 0)
    prec = args.precision
    if prec == "auto":
        prec = "bf16" if cuda and cap[0] >= 8 else ("fp16" if cuda else "fp32")
    print(f"device={'cuda:' + torch.cuda.get_device_name(0) if cuda else 'cpu'} capability={cap} precision={prec}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # bf16 на Ampere+: веса bf16; fp16 (T4): веса fp32 + autocast fp16 (иначе переполнения)
    load_dtype = torch.bfloat16 if prec == "bf16" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=load_dtype)
    model.config.use_cache = False

    train, tstats = build_examples(Path(args.data_dir) / args.train_file, tok, args.max_len)
    evals, estats = build_examples(Path(args.data_dir) / args.eval_file, tok, args.max_len)
    if args.dry_run:
        train, evals = train[:2], evals[:2]
    print("train", tstats, "eval", estats, flush=True)

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                         target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    else:
        for n, p in model.named_parameters():
            p.requires_grad = ("language_model" in n) and not (
                args.freeze_embeddings and "embed_tokens" in n)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"full FT trainable params: {n_tr / 1e6:.1f}M", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out / "checkpoints"
    steps_per_epoch = math.ceil(len(train) / (args.bsz * args.grad_accum))
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        save_only_model=True,          # без состояния оптимизатора: full FT иначе ~7 ГБ на чекпойнт
        per_device_train_batch_size=args.bsz, per_device_eval_batch_size=args.bsz,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, num_train_epochs=args.epochs, max_steps=args.max_steps,
        lr_scheduler_type="cosine", warmup_steps=args.warmup, weight_decay=args.wd,  # <1 — доля шагов
        fp16=prec == "fp16", bf16=prec == "bf16",
        logging_steps=5, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.eval_steps, save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", seed=args.seed, dataloader_num_workers=2,
        remove_unused_columns=False, max_grad_norm=1.0,
    )

    class Monitor(TrainerCallback):
        t0 = time.time()

        def on_step_end(self, a, state, control, **kw):
            if args.time_budget_min and time.time() - self.t0 > args.time_budget_min * 60:
                print(f"time budget {args.time_budget_min} min reached at step {state.global_step}", flush=True)
                control.should_training_stop = True
                control.should_save = True
                control.should_evaluate = True

        def on_log(self, a, state, control, logs=None, **kw):
            if logs:
                logs = dict(logs, elapsed_s=round(time.time() - self.t0, 1))
                if cuda:
                    logs["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                with (out / "train_log.jsonl").open("a") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    class SFTTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = target_only_loss(model, inputs, num_items_in_batch)
            if isinstance(num_items_in_batch, torch.Tensor):
                loss = loss.to(num_items_in_batch.device) if loss.device != num_items_in_batch.device else loss
            return (loss, None) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss = target_only_loss(model, inputs)
            return loss.detach(), None, None

    trainer = SFTTrainer(model=model, args=targs, train_dataset=train, eval_dataset=evals,
                         data_collator=Collator(tok.pad_token_id), callbacks=[Monitor()])
    if args.dry_run:
        print("dry-run eval:", trainer.evaluate(), flush=True)
        batch = Collator(tok.pad_token_id)(train[:2])
        ref = trainer.model(**batch).loss.item()
        loss = target_only_loss(trainer.model, batch)
        print(f"dry-run: HF loss {ref:.4f} vs target-only loss {loss.item():.4f}", flush=True)
        assert abs(ref - loss.item()) < 1e-3 * max(1, abs(ref))
        loss.backward()
        n_grad = sum(1 for p in trainer.model.parameters() if p.requires_grad and p.grad is not None
                     and p.grad.abs().sum() > 0)
        print(f"dry-run: loss={loss.item():.4f}, trainable params with nonzero grad: {n_grad}", flush=True)
        assert n_grad > 0
        print("DRY RUN OK (веса не обновлялись и не сохранялись)", flush=True)
        return
    # проверка, что параметры действительно обновляются
    probe_name, probe = next((n, p) for n, p in model.named_parameters() if p.requires_grad)
    before = probe.detach().float().clone()
    ckpts = sorted(ckpt_dir.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=bool(args.resume and ckpts))
    delta = (probe.detach().float() - before).abs().max().item()
    metrics = trainer.evaluate()
    summary = {"args": vars(args), "precision": prec, "train_stats": tstats, "eval_stats": estats,
               "steps_per_epoch": steps_per_epoch, "train_metrics": result.metrics,
               "final_eval": metrics, "best_checkpoint": trainer.state.best_model_checkpoint,
               "probe_param": probe_name, "probe_max_abs_delta": delta}
    print(json.dumps(summary, indent=1, default=str), flush=True)
    assert delta > 0, "параметры не обновились"

    # слияние и сохранение в исходном формате HF
    merged_dir = out / "merged"
    if args.mode == "lora" and not args.no_merge:
        model = trainer.model.merge_and_unload()
    elif args.mode == "lora":
        trainer.model.save_pretrained(out / "adapter")
        model = None
    if model is not None:
        model = model.to(torch.bfloat16)
        model.config.use_cache = True
        model.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        # остальные файлы исходной модели (processor/chat template), нужны конвертеру
        from huggingface_hub import snapshot_download
        src = Path(args.model) if Path(args.model).exists() else Path(snapshot_download(args.model))
        import shutil
        for name in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja",
                     "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
            if (src / name).exists():
                shutil.copy(src / name, merged_dir / name)
        summary["merged_dir"] = str(merged_dir)
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
