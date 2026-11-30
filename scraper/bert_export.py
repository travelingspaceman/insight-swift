"""
A traceable BERT encoder built from a Hugging Face checkpoint's weights.

Why this exists
---------------
Core ML conversion of `transformers` BertModel.forward fails on this toolchain
(transformers 5.2, torch 2.10, coremltools 9.0). The failures are all in
`transformers`' own plumbing rather than in BERT itself:

    torch.jit.trace  -> TypeError: only 0-dimensional arrays can be converted
                        to Python scalars   (an int() cast in BertEmbeddings)
    torch.export     -> NotImplementedError: Unsupported fx node new_ones
                        (attention-mask construction in masking_utils)

Chasing those one at a time is a losing game: they are version-coupled to
library internals that exist to support training, batching and generation, none
of which a fixed-shape query encoder needs.

So this module reimplements the forward pass using only plain torch ops that
coremltools supports, loading the *same weights*. BERT's architecture is fully
specified by its config (absolute positions, post-LayerNorm, GELU), so this is
transcription, not reinvention -- and `verify_against_reference` checks it
numerically against the Hugging Face model rather than trusting the
transcription. If the two ever disagree, the build fails.

Scope: absolute-position, post-LayerNorm BERT encoders -- the MiniLM, mpnet,
bge, gte and arctic-embed families. NOT ModernBERT (RoPE, alternating local and
global attention), which is one reason granite-embedding-small-english-r2 was
rejected during model selection.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TraceableBertEncoder(nn.Module):
    """
    BERT forward pass over a fixed-length input, ending in a pooled, L2-normalised
    embedding.

    Pooling and normalisation live inside the graph so the Swift side cannot get
    them wrong: `EmbeddingService` reads a unit vector straight out of Core ML.
    """

    def __init__(self, hf_model: nn.Module, pooling: str = "cls", *, seq_length: int):
        super().__init__()
        config = hf_model.config
        if getattr(config, "position_embedding_type", "absolute") != "absolute":
            raise ValueError(
                f"unsupported position_embedding_type "
                f"{config.position_embedding_type!r}; this module handles absolute "
                f"positions only"
            )
        if config.hidden_act not in ("gelu", "gelu_new"):
            raise ValueError(f"unsupported activation {config.hidden_act!r}")
        if pooling not in ("cls", "mean"):
            raise ValueError(f"unsupported pooling {pooling!r}")

        self.pooling = pooling
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.layer_norm_eps = config.layer_norm_eps

        # Shapes are baked in as Python ints rather than read from the tensor at
        # runtime. Reading `hidden.shape` during tracing emits aten::size ->
        # aten::Int, which is the exact op coremltools cannot convert
        # ("only 0-dimensional arrays can be converted to Python scalars"). The
        # graph is fixed-shape by design, so there is nothing to lose here.
        self.seq_length = seq_length
        self.batch_size = 1
        # Position ids are constant for a fixed-shape graph; registering them as
        # a buffer keeps arange out of the traced graph entirely.
        self.register_buffer(
            "position_ids",
            torch.arange(seq_length, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "token_type_ids",
            torch.zeros(1, seq_length, dtype=torch.long),
            persistent=False,
        )

        if seq_length > config.max_position_embeddings:
            raise ValueError(
                f"seq_length {seq_length} exceeds the model's "
                f"max_position_embeddings {config.max_position_embeddings}"
            )

        embeddings = hf_model.embeddings
        self.word_embeddings = embeddings.word_embeddings
        self.position_embeddings = embeddings.position_embeddings
        self.token_type_embeddings = embeddings.token_type_embeddings
        self.embeddings_layer_norm = embeddings.LayerNorm

        self.layers = hf_model.encoder.layer

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(self.position_ids)
            + self.token_type_embeddings(self.token_type_ids)
        )
        hidden = self.embeddings_layer_norm(hidden)

        # Additive attention mask, shaped (batch, 1, 1, seq) so it broadcasts over
        # heads and query positions. -10000.0 rather than -inf: finite values keep
        # softmax well-behaved in float16, which Core ML may use internally.
        additive_mask = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0

        for layer in self.layers:
            hidden = self._apply_layer(layer, hidden, additive_mask)

        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        return torch.nn.functional.normalize(pooled, p=2, dim=1)

    def _apply_layer(
        self, layer: nn.Module, hidden: torch.Tensor, additive_mask: torch.Tensor
    ) -> torch.Tensor:
        attention = layer.attention
        self_attention = attention.self

        batch, seq_length = self.batch_size, self.seq_length

        def to_heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(
                batch, seq_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query = to_heads(self_attention.query(hidden))
        key = to_heads(self_attention.key(hidden))
        value = to_heads(self_attention.value(hidden))

        # Written out rather than calling scaled_dot_product_attention: the SDPA
        # wrapper is one of the paths that fails to convert.
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores + additive_mask
        probabilities = torch.softmax(scores, dim=-1)

        context = torch.matmul(probabilities, value)
        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(batch, seq_length, self.num_heads * self.head_dim)
        )

        attention_output = attention.output.dense(context)
        hidden = attention.output.LayerNorm(attention_output + hidden)

        intermediate = torch.nn.functional.gelu(layer.intermediate.dense(hidden))
        layer_output = layer.output.dense(intermediate)
        return layer.output.LayerNorm(layer_output + hidden)


def verify_against_reference(
    encoder: TraceableBertEncoder,
    hf_model: nn.Module,
    tokenizer,
    *,
    seq_length: int,
    pooling: str,
    tolerance: float = 1e-4,
) -> float:
    """
    Check the transcription numerically against the Hugging Face model.

    Returns the minimum cosine similarity over the probe texts. Raises if any
    probe falls below `1 - tolerance`.

    This is the check that makes reimplementing the forward pass safe: a
    transposed reshape or a missing residual yields plausible unit vectors, so
    the only way to know the graph is right is to compare it to the reference.
    """
    # Probes chosen to exercise the mask: a short query (mostly padding), a
    # prefixed query, a long one (little padding), and a single token.
    probes = [
        "the oneness of mankind",
        "Represent this sentence for searching relevant passages: unity of religion",
        " ".join(
            ["Baha'u'llah proclaimed the oneness of mankind in the Kitab-i-Iqan"] * 20
        ),
        "x",
    ]

    worst = 1.0
    encoder.eval()
    hf_model.eval()
    for text in probes:
        batch = tokenizer(
            text,
            padding="max_length",
            max_length=seq_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            mine = encoder(batch["input_ids"], batch["attention_mask"])

            tokens = hf_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            )[0]
            if pooling == "cls":
                reference = tokens[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).float()
                reference = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            reference = torch.nn.functional.normalize(reference, p=2, dim=1)

        cosine = float(
            torch.nn.functional.cosine_similarity(mine, reference, dim=1).min()
        )
        worst = min(worst, cosine)
        if cosine < 1.0 - tolerance:
            raise AssertionError(
                f"traceable encoder diverges from transformers (cosine {cosine:.6f}) "
                f"on probe {text[:60]!r} -- the reimplemented forward pass is wrong"
            )
    return worst
