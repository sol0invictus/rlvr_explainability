"""Bias-Only GRPO: freeze ALL model weights and train ONLY 36 static layer residual vectors.

Tests the constructive converse of the Constant Nudge hypothesis:
  Can pure RLVR (GRPO/DAPO) learn a reasoning task by optimizing ONLY 36 input-independent
  bias vectors (36 x 2560 = 92,160 params = 0.0023% of Qwen3-4B, ~180x fewer than r=8 LoRA)?

Each decoder layer l adds a constant vector:
    b_l = scale_l * resid_bias_l
where scale_l is the frozen base model's residual stream RMS at layer l (so AdamW steps are
depth-invariant across layers whose residual norms span 2 orders of magnitude).

Syncs the 36 vectors directly into colocated vLLM (enforce_eager=True, enable_prefix_caching=False)
via forward hooks on vLLM's Qwen3DecoderLayer, and saves ONLY ~360 KB `bias_vectors.pt` per checkpoint
(never duplicating the 8 GB frozen base weights on disk).

Usage:
  .venv-vllm/bin/python experiments/constant_nudge/scripts/bias_rl/train_bias_grpo.py <config.yaml> [--max_steps N]
"""

import argparse
import json
import os
import sys
import torch
import torch.nn as nn
import yaml

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
import trl.generation.vllm_generation as trl_vllm_mod

from environments import load_environment
from callbacks.generation_logger import GenerationLoggingCallback


# Patch TRL's colocate vLLM constructor to force eager mode & disable prefix caching so our
# live residual-bias hooks always take effect cleanly on every step without stale graphs/KV.
_ORIG_VLLM_LLM = trl_vllm_mod.LLM


def _eager_vllm_llm(*args, **kwargs):
    kwargs["enforce_eager"] = True
    kwargs["enable_prefix_caching"] = False
    return _ORIG_VLLM_LLM(*args, **kwargs)


trl_vllm_mod.LLM = _eager_vllm_llm


def attach_resid_biases(model, scales):
    """Freeze all base weights and attach 1 fp32 residual bias Parameter per decoder layer."""
    for p in model.parameters():
        p.requires_grad = False

    hidden = model.config.hidden_size
    n_layers = len(model.model.layers)
    assert len(scales) == n_layers, f"scales len {len(scales)} != n_layers {n_layers}"

    for l, layer in enumerate(model.model.layers):
        layer.resid_bias = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        layer.register_buffer(
            "resid_bias_scale",
            torch.tensor(float(scales[l]), dtype=torch.float32),
            persistent=False,
        )

        def make_hook():
            def hook(mod, inp, out):
                if torch.is_tensor(out):
                    b = (mod.resid_bias * mod.resid_bias_scale).to(dtype=out.dtype, device=out.device)
                    return out + b
                h0 = out[0]
                b = (mod.resid_bias * mod.resid_bias_scale).to(dtype=h0.dtype, device=h0.device)
                return (h0 + b,) + out[1:]
            return hook

        layer.register_forward_hook(make_hook())

    # Required so gradient checkpointing propagates grads into layer hooks even though embed_tokens is frozen
    model.enable_input_require_grads()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[BiasRL] Attached {n_layers} residual biases: trainable={trainable:,} / {total:,} ({100*trainable/total:.5f}%)")
    return n_layers


def export_bias_state(model):
    """Extract {l: effective_b_l}, raw resid_bias, and scales onto CPU."""
    eff = {}
    raw = {}
    scales = []
    for l, layer in enumerate(model.model.layers):
        sc = float(layer.resid_bias_scale.item())
        r = layer.resid_bias.detach().float().cpu().clone()
        scales.append(sc)
        raw[l] = r
        eff[l] = r * sc
    return {"resid_mean": eff, "raw_bias": raw, "scales": scales}


class BiasNormLogCallback(TrainerCallback):
    """Log effective static bias norms by quartile every logging step."""
    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if model is None or logs is None:
            return
        unwrapped = model.module if hasattr(model, "module") else model
        norms = [
            float((layer.resid_bias.detach().float() * layer.resid_bias_scale.float()).norm().item())
            for layer in unwrapped.model.layers
        ]
        raw_norms = [
            float(layer.resid_bias.detach().float().norm().item())
            for layer in unwrapped.model.layers
        ]
        n = len(norms)
        q = n // 4
        logs["bias/eff_norm_mean"] = round(sum(norms) / n, 4)
        logs["bias/eff_norm_q0"] = round(sum(norms[:q]) / q, 4)
        logs["bias/eff_norm_q1"] = round(sum(norms[q:2*q]) / q, 4)
        logs["bias/eff_norm_q2"] = round(sum(norms[2*q:3*q]) / q, 4)
        logs["bias/eff_norm_q3"] = round(sum(norms[3*q:]) / (n - 3*q), 4)
        logs["bias/raw_norm_mean"] = round(sum(raw_norms) / n, 4)


class BiasGRPOTrainer(GRPOTrainer):
    """GRPOTrainer subclass that syncs only the 36 residual bias vectors into colocated vLLM
    and saves only ~360 KB `bias_vectors.pt` per checkpoint instead of 8 GB frozen base weights.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.use_vllm and self.vllm_mode == "colocate":
            self._patch_vllm_bias_sync()

    def _patch_vllm_bias_sync(self):
        vg = self.vllm_generation
        orig_iter = vg._iter_named_params
        orig_sync = vg.sync_weights

        # Mutable list of 36 bias tensors read by vLLM forward hooks
        n_layers = len(self.model.model.layers)
        bias_bufs = [None] * n_layers
        hooks_installed = {"done": False}

        def filtered_iter():
            for name, param in orig_iter():
                if name.endswith(".resid_bias") or name.endswith(".resid_bias_scale"):
                    continue
                yield name, param

        def install_vllm_hooks_once():
            if hooks_installed["done"]:
                return
            vllm_model = vg.llm.llm_engine.model_executor.driver_worker.model_runner.model
            for l, vlayer in enumerate(vllm_model.model.layers):
                def mk(l=l):
                    def h(mod, inp, out):
                        b = bias_bufs[l]
                        if b is None:
                            return out
                        if torch.is_tensor(out):
                            return out + b
                        return (out[0] + b,) + out[1:]
                    return h
                vlayer.register_forward_hook(mk())
            hooks_installed["done"] = True
            print(f"[BiasRL] Installed {n_layers} live residual-bias hooks on colocated vLLM.", flush=True)

        def sync_with_biases():
            # Sync frozen base weights (wakes vLLM from sleep level 2 cleanly)
            orig_sync()
            install_vllm_hooks_once()
            # Copy the 36 updated effective bias vectors into vLLM hook buffers
            vllm_model = vg.llm.llm_engine.model_executor.driver_worker.model_runner.model
            dev = next(vllm_model.parameters()).device
            dtype = next(vllm_model.parameters()).dtype
            hf_model = self.accelerator.unwrap_model(self.model)
            for l, layer in enumerate(hf_model.model.layers):
                b = (layer.resid_bias.detach().float() * layer.resid_bias_scale.float()).to(device=dev, dtype=dtype)
                bias_bufs[l] = b

        vg._iter_named_params = filtered_iter
        vg.sync_weights = sync_with_biases

    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        hf_model = self.accelerator.unwrap_model(self.model)
        state = export_bias_state(hf_model)
        out_path = os.path.join(output_dir, "bias_vectors.pt")
        torch.save(state, out_path)
        print(f"[BiasRL] Saved bias vectors -> {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="Path to YAML config")
    p.add_argument("--max_steps", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    env = load_environment(config)
    dataset = env.get_dataset(config)

    system_prompt = config.get("system_prompt")
    if system_prompt:
        system_prompt = system_prompt.strip()
        def add_sys(ex):
            pr = ex["prompt"]
            if not any(m.get("role") == "system" for m in pr):
                ex["prompt"] = [{"role": "system", "content": system_prompt}] + pr
            return ex
        dataset = dataset.map(add_sys)

    reward_funcs = env.get_reward_functions()
    gen_log_conf = config.get("generation_logging", {})
    gen_cb = None
    if gen_log_conf.get("enabled", False):
        log_dir = gen_log_conf.get("log_dir", os.path.join(config["training"]["output_dir"], "generations"))
        gen_cb = GenerationLoggingCallback(
            log_dir=log_dir,
            every_n_steps=gen_log_conf.get("every_n_steps", 25),
            print_n_examples=gen_log_conf.get("print_n_examples", 2),
        )
        reward_funcs = gen_cb.wrap_reward_funcs(reward_funcs)

    model_conf = config["model"]
    model_path = model_conf["name_or_path"]
    attn_impl = model_conf.get("attn_implementation", None)
    print(f"[BiasRL] Loading base model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=model_conf.get("torch_dtype", "bfloat16"),
        **({"attn_implementation": attn_impl} if attn_impl else {}),
    )
    if hasattr(model, "model"):
        model.model.do_not_compile = True
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None and config.get("chat_template"):
        tokenizer.chat_template = config["chat_template"]

    # Load per-layer residual RMS scales (depth-invariant parameterization)
    bias_conf = config.get("bias_rl", {})
    rms_path = bias_conf.get("base_rms_path")
    scale_mult = float(bias_conf.get("scale_mult", 1.0))
    if rms_path and os.path.exists(rms_path):
        scales = [s * scale_mult for s in json.load(open(rms_path))]
        print(f"[BiasRL] Loaded base_resid_rms from {rms_path} (scale_mult={scale_mult}): L0={scales[0]:.3f} .. L35={scales[-1]:.3f}")
    else:
        n_layers = len(model.model.layers)
        scales = [scale_mult] * n_layers
        print(f"[BiasRL] Using uniform scales={scale_mult} across {n_layers} layers")

    attach_resid_biases(model, scales)

    tr_conf = config["training"]
    gen_conf = config.get("generation", {})
    vllm_conf = config.get("vllm", {})
    use_vllm = vllm_conf.get("enabled", True)
    max_steps = args.max_steps if args.max_steps is not None else tr_conf.get("max_steps", 250)
    num_gen = gen_conf.get("num_generations", 8)
    bs = tr_conf.get("per_device_train_batch_size", 2)
    gen_bs = gen_conf.get("generation_batch_size", num_gen * bs)

    training_args = GRPOConfig(
        output_dir=tr_conf["output_dir"],
        learning_rate=float(tr_conf["learning_rate"]),
        loss_type=tr_conf.get("loss_type", "dapo"),
        beta=float(tr_conf.get("beta", 0.0)),
        remove_unused_columns=False,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=tr_conf.get("gradient_accumulation_steps", 4),
        num_train_epochs=tr_conf.get("num_train_epochs", 1),
        bf16=tr_conf.get("bf16", True),
        max_completion_length=gen_conf.get("max_completion_length", 1024),
        num_generations=num_gen,
        generation_batch_size=gen_bs,
        temperature=gen_conf.get("temperature", 1.0),
        report_to=tr_conf.get("report_to", ["tensorboard"]),
        logging_steps=tr_conf.get("logging_steps", 1),
        save_strategy=tr_conf.get("save_strategy", "steps"),
        save_steps=tr_conf.get("save_steps", 50),
        save_total_limit=tr_conf.get("save_total_limit", None),
        save_only_model=True,
        max_steps=max_steps,
        warmup_steps=tr_conf.get("warmup_steps", 0),
        weight_decay=tr_conf.get("weight_decay", 0.0),
        scale_rewards=tr_conf.get("scale_rewards", "none"),
        mask_truncated_completions=tr_conf.get("mask_truncated_completions", True),
        epsilon=tr_conf.get("epsilon", 0.2),
        epsilon_high=tr_conf.get("epsilon_high", 5.0),
        seed=config.get("seed", 43),
        max_grad_norm=tr_conf.get("max_grad_norm", 1.0),
        lr_scheduler_type=tr_conf.get("lr_scheduler_type", "constant"),
        gradient_checkpointing=tr_conf.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=tr_conf.get("dataloader_num_workers", 0),
        use_vllm=use_vllm,
        **({
            "vllm_mode": vllm_conf.get("mode", "colocate"),
            "vllm_gpu_memory_utilization": vllm_conf.get("gpu_memory_utilization", 0.5),
            "vllm_enable_sleep_mode": vllm_conf.get("enable_sleep_mode", True),
            "vllm_max_model_length": vllm_conf.get("max_model_length", 1536),
        } if use_vllm else {}),
    )

    cbs = [BiasNormLogCallback()]
    if gen_cb is not None:
        cbs.append(gen_cb)

    trainer = BiasGRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=cbs,
    )

    print("[BiasRL] Starting Bias-Only GRPO training...", flush=True)
    trainer.train()
    trainer.save_model(tr_conf["output_dir"])
    print("[BiasRL] Training complete.", flush=True)


if __name__ == "__main__":
    main()
