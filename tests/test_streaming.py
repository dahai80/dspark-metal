from __future__ import annotations

from contextlib import nullcontext

import mlx.core as mx


def test_generator_stream_from_tokens_decodes_incremental_deltas(monkeypatch):
    from dspark_metal.api import DSparkGenerator
    from dspark_metal.runtime import DSparkRuntimeEvent

    def fake_dspark_generate_stream(**kwargs):
        yield DSparkRuntimeEvent(token_ids=[1], output_tokens=[99, 1])
        yield DSparkRuntimeEvent(token_ids=[2, 3], output_tokens=[99, 1, 2, 3])
        yield DSparkRuntimeEvent(
            token_ids=[],
            output_tokens=[99, 1, 2, 3],
            metrics={"num_input_tokens": 1, "num_output_tokens": 3},
            finished=True,
        )

    class FakeTokenizer:
        def decode(self, tokens, skip_special_tokens=False):
            pieces = {1: "Hel", 2: "lo", 3: "!"}
            return "".join(pieces[token] for token in tokens)

    class FakeTarget:
        model = object()
        tokenizer = FakeTokenizer()

        def stop_token_ids(self):
            return set()

    class FakeDraft:
        target_layer_ids: list[int] = []

    monkeypatch.setattr(
        "dspark_metal.api.dspark_generate_stream",
        fake_dspark_generate_stream,
    )
    monkeypatch.setattr("dspark_metal.api.wired_limit", lambda model: nullcontext())

    generator = object.__new__(DSparkGenerator)
    generator.target = FakeTarget()
    generator.draft = FakeDraft()

    events = list(
        generator.stream_from_tokens(
            mx.array([99], dtype=mx.uint32),
            max_new_tokens=3,
        )
    )

    assert [event.delta for event in events] == ["Hel", "lo!", ""]
    assert events[-1].finished is True
    assert events[-1].text == "Hello!"
    assert events[-1].metrics == {"num_input_tokens": 1, "num_output_tokens": 3}
