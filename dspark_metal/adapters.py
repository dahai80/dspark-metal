from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load
from mlx_lm.models import cache as cache_lib
from mlx_lm.models import qwen3


def resolve_model_path(path_or_repo: str) -> Path:
    path = Path(path_or_repo)
    if path.exists():
        return path
    return Path(snapshot_download(path_or_repo))


class MLXTargetAdapter:
    family: str = "unknown"

    def resolve_target_model_path(self, path_or_repo: str) -> Path:
        return resolve_model_path(path_or_repo)

    def build_prompt(
        self, tokenizer, prompt_text: str, enable_thinking: bool = False
    ) -> mx.array:
        raise NotImplementedError

    def stop_token_ids(self, tokenizer) -> set[int]:
        raise NotImplementedError

    def make_cache(self, model) -> list[Any]:
        return model.make_cache()

    def embed_tokens(self, model, tokens: mx.array) -> mx.array:
        raise NotImplementedError

    def lm_head_logits(self, model, hidden_states: mx.array) -> mx.array:
        raise NotImplementedError

    def lm_head_argmax(self, model, hidden_states: mx.array) -> mx.array:
        # Hook for greedy verifier experiments; architecture-specific adapters
        # can replace this with a fused top-1 LM-head kernel.
        logits = self.lm_head_logits(model, hidden_states)
        return mx.argmax(logits, axis=-1).astype(mx.uint32)

    def forward_with_hidden_states(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        raise NotImplementedError

    def forward_verifier_states(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        raise NotImplementedError(
            f"{self.family} does not expose verifier states before the LM head."
        )

    def forward_accept_all_block(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        logits, target_hidden = self.forward_with_hidden_states(
            model,
            inputs,
            cache,
            layer_ids,
        )
        return logits[:, -1:, :], target_hidden

    def rewind_kv_caches(self, cache: list[Any], num_tokens: int) -> None:
        raise NotImplementedError

    def cache_summary(self, cache: list[Any]) -> str:
        raise NotImplementedError


class Qwen3TargetAdapter(MLXTargetAdapter):
    family = "qwen3"

    def build_prompt(
        self, tokenizer, prompt_text: str, enable_thinking: bool = False
    ) -> mx.array:
        # Thinking defaults OFF: the released DSpark drafts were trained on
        # non-thinking data, and <think> traces roughly halve acceptance
        # length (see README "Thinking mode"). Opt in with enable_thinking.
        messages = [{"role": "user", "content": prompt_text}]
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        return mx.array(tokens, dtype=mx.uint32)

    def stop_token_ids(self, tokenizer) -> set[int]:
        eos_token_ids = tokenizer.eos_token_ids
        if isinstance(eos_token_ids, int):
            return {eos_token_ids}
        return set(eos_token_ids)

    def make_cache(self, model) -> list[Any]:
        return [cache_lib.KVCache() for _ in model.layers]

    def embed_tokens(self, model, tokens: mx.array) -> mx.array:
        return model.model.embed_tokens(tokens)

    def lm_head_logits(self, model, hidden_states: mx.array) -> mx.array:
        if model.args.tie_word_embeddings:
            return model.model.embed_tokens.as_linear(hidden_states)
        return model.lm_head(hidden_states)

    def _forward_states(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        # Tap convention (reference extract_context_feature): layer_id maps to
        # the *output of* decoder layer layer_id (HF hidden_states[layer_id+1]);
        # -1 means the embedding output. layer_ids are strictly increasing, so
        # collecting in forward order preserves the concat order.
        text_model = model.model
        hidden_states = text_model.embed_tokens(inputs)
        mask = qwen3.create_attention_mask(hidden_states, cache[0])

        selected_hidden_states: list[mx.array] = []
        target_layer_ids = set(layer_ids)
        if -1 in target_layer_ids:
            selected_hidden_states.append(hidden_states)
        for idx, (layer, layer_cache) in enumerate(zip(text_model.layers, cache)):
            hidden_states = layer(hidden_states, mask=mask, cache=layer_cache)
            if idx in target_layer_ids:
                selected_hidden_states.append(hidden_states)

        norm_hidden_states = text_model.norm(hidden_states)
        target_hidden = mx.concatenate(selected_hidden_states, axis=-1)
        return norm_hidden_states, target_hidden

    def forward_with_hidden_states(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        norm_hidden_states, target_hidden = self._forward_states(
            model,
            inputs,
            cache,
            layer_ids,
        )
        logits = self.lm_head_logits(model, norm_hidden_states)
        return logits, target_hidden

    def forward_verifier_states(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        return self._forward_states(model, inputs, cache, layer_ids)

    def forward_accept_all_block(
        self,
        model,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        norm_hidden_states, target_hidden = self._forward_states(
            model,
            inputs,
            cache,
            layer_ids,
        )
        return self.lm_head_logits(model, norm_hidden_states[:, -1:, :]), target_hidden

    def rewind_kv_caches(self, cache: list[Any], num_tokens: int) -> None:
        for layer_cache in cache:
            if isinstance(layer_cache, cache_lib.KVCache):
                layer_cache.trim(num_tokens)

    def cache_summary(self, cache: list[Any]) -> str:
        return " ".join(
            f"{idx}:kv={layer_cache.offset}"
            for idx, layer_cache in enumerate(cache)
            if isinstance(layer_cache, cache_lib.KVCache)
        )


ADAPTERS: dict[str, type[MLXTargetAdapter]] = {
    "qwen3": Qwen3TargetAdapter,
}


def adapter_for_model_type(model_type: str) -> type[MLXTargetAdapter] | None:
    return ADAPTERS.get(model_type)


@dataclass
class LoadedTargetModel:
    requested_model: str
    resolved_model_path: Path
    model: Any
    tokenizer: Any
    adapter: MLXTargetAdapter

    def build_prompt(self, prompt_text: str, enable_thinking: bool = False) -> mx.array:
        return self.adapter.build_prompt(
            self.tokenizer, prompt_text, enable_thinking=enable_thinking
        )

    def stop_token_ids(self) -> set[int]:
        return self.adapter.stop_token_ids(self.tokenizer)

    def make_cache(self) -> list[Any]:
        return self.adapter.make_cache(self.model)

    def embed_tokens(self, tokens: mx.array) -> mx.array:
        return self.adapter.embed_tokens(self.model, tokens)

    def lm_head_logits(self, hidden_states: mx.array) -> mx.array:
        return self.adapter.lm_head_logits(self.model, hidden_states)

    def lm_head_argmax(self, hidden_states: mx.array) -> mx.array:
        return self.adapter.lm_head_argmax(self.model, hidden_states)

    def forward_with_hidden_states(
        self,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        return self.adapter.forward_with_hidden_states(
            self.model,
            inputs,
            cache,
            layer_ids,
        )

    def forward_verifier_states(
        self,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        return self.adapter.forward_verifier_states(
            self.model,
            inputs,
            cache,
            layer_ids,
        )

    def forward_accept_all_block(
        self,
        inputs: mx.array,
        cache: list[Any],
        layer_ids: list[int],
    ) -> tuple[mx.array, mx.array]:
        return self.adapter.forward_accept_all_block(
            self.model,
            inputs,
            cache,
            layer_ids,
        )

    def rewind_kv_caches(self, cache: list[Any], num_tokens: int) -> None:
        self.adapter.rewind_kv_caches(cache, num_tokens)

    def cache_summary(self, cache: list[Any]) -> str:
        return self.adapter.cache_summary(cache)


def load_target_model(
    path_or_repo: str,
    model_config: dict[str, Any] | None = None,
) -> LoadedTargetModel:
    base_path = resolve_model_path(path_or_repo)
    config = json.loads((base_path / "config.json").read_text())
    model_type = config.get("model_type")
    adapter_cls = adapter_for_model_type(model_type)
    if adapter_cls is None:
        registered = ", ".join(sorted(ADAPTERS))
        raise NotImplementedError(
            f"Unsupported MLX DSpark target model_type={model_type!r} for "
            f"{path_or_repo!r}. A matching DSpark draft checkpoint is not enough; "
            "the target family also needs an MLX adapter for hidden-state "
            "extraction and exact cache rollback. Current adapters: "
            f"{registered}."
        )

    adapter = adapter_cls()
    resolved_model_path = adapter.resolve_target_model_path(path_or_repo)
    # model_config entries (e.g. a rope_scaling YaRN override for exploratory
    # long-context benchmarks) are merged over the checkpoint's config.json.
    model, tokenizer = load(str(resolved_model_path), model_config=model_config)
    return LoadedTargetModel(
        requested_model=path_or_repo,
        resolved_model_path=resolved_model_path,
        model=model,
        tokenizer=tokenizer,
        adapter=adapter,
    )
