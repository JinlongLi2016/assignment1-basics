from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from cs336_basics.unites import *


import os
import regex as re

import time
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """
    from cs336_basics.unites import LinearLayer
    my_linear = LinearLayer(in_features=d_in, out_features=d_out)
    print(my_linear, f"d_in: {d_in}, d_out: {d_out}. --- weights {weights.shape}")
    my_linear.load_state_dict(dict(weight = weights))
    return my_linear(in_features)


from cs336_basics.unites import Embedding

def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """
    embd = Embedding(num_embeddings=vocab_size, 
                     embedding_dim= d_model)
    embd.load_state_dict(dict(weight = weights))
    return embd(token_ids)

from cs336_basics.unites import FFNLLM
def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    ffn = FFNLLM(d_model=d_model, d_ff = d_ff)
    sd = {
        "w1.weight": w1_weight,
        "w2.weight": w2_weight,
        "w3.weight" :w3_weight,
    }
    print(ffn)
    for k, v in sd.items():
        print(f"key: {k}, v: {v.shape}")
    ffn.load_state_dict(sd)

    return ffn(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    print(f"mask:  shape {mask.shape}")
    print(mask[0, 0])
    return scaled_dot_product_attention(Q, K, V, mask)


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    mha = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads)
    print(f"in_features: {in_features.shape}, d_model: {d_model}, num_heads: {num_heads}")
    # print(f"q_proj_weight.shape: {q_proj_weight.shape}, o_proj_weight.shape: {o_proj_weight.shape} | mha.weights_q: {mha.weights_q.shape} | mha.linar_o.weights.shape {mha.linar_o.weights.shape}")
    # q_proj_weight.shape: torch.Size([64, 64]), o_proj_weight.shape: torch.Size([64, 64])
    # mha.linar_q.weights: torch.Size([256, 64])
    # mha.linar_o.weights.shape torch.Size([64, 256])

    with torch.no_grad():
        d_k, d_in = q_proj_weight.shape
        try:
            mha.weights_q.data = q_proj_weight
            mha.weights_k.data = k_proj_weight
            mha.weights_v.data = v_proj_weight
            mha.weights_o.data = o_proj_weight
        except:
            mha.q_proj.weight.data = q_proj_weight
            mha.k_proj.weight.data = k_proj_weight
            mha.v_proj.weight.data = v_proj_weight
            mha.output_proj.weight.data = o_proj_weight

    return mha(in_features)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    d_k = d_model // num_heads # each head embed dim
    pe_cfg = dict(
        theta = theta, d_k = d_k, max_seq_len = max_seq_len,
    )
    mha = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, pe_cfg=pe_cfg)
    print(f"in_features: {in_features.shape}, d_model: {d_model}, num_heads: {num_heads}")

    with torch.no_grad():
        d_k, d_in = q_proj_weight.shape
        try:
            mha.weights_q.data = q_proj_weight
            mha.weights_k.data = k_proj_weight
            mha.weights_v.data = v_proj_weight
            mha.weights_o.data = o_proj_weight
        except:
            mha.q_proj.weight.data = q_proj_weight
            mha.k_proj.weight.data = k_proj_weight
            mha.v_proj.weight.data = v_proj_weight
            mha.output_proj.weight.data = o_proj_weight


    return mha(in_features, token_positions)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    print(f"function param: theta: {theta}, d_k: {d_k}, max_seq_len: {max_seq_len}, in_query_or_key.shape {in_query_or_key.shape}")
    rope = Rope(theta=theta, d_k=d_k, max_seq_len=max_seq_len, device=None)
    return rope(in_query_or_key, token_positions)

def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    print(f"d_ff: {d_ff}, d_model: {d_model}, d_ff: {d_ff}")
    for k, v in weights.items():
        print(f"{k}, size: {v.shape}")
    pe_cfg =dict(
        theta = theta,
        d_k = d_model // num_heads, # this is related to internal impl
        max_seq_len = max_seq_len,
    )

    block = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, pe_cfg=pe_cfg)
    block.load_state_dict(weights, strict=True)

    return block(in_features)


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    t = Transformer(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=rope_theta
    )
    t.load_state_dict(weights, strict=True)
    return t(in_indices)


from cs336_basics.unites import RMSNorm
def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    rms_norm = RMSNorm(d_model=d_model, eps=eps)
    rms_norm.load_state_dict(dict(weight = weights))
    return rms_norm(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    raise NotImplementedError


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    starts = np.random.randint(
        low=0,
        high=len(dataset) - context_length,
        size=(batch_size,)
    )
    X, Y = [], []
    for start in (starts):
        X.append(dataset[start: start + context_length])
        Y.append(dataset[start + 1: start + 1 + context_length])
    X, Y = np.vstack(X), np.vstack(Y)

    print(f"X.shape: {X.shape}, Y.shape: {Y.shape}")
    return torch.from_numpy(X).to(device=device), torch.from_numpy(Y).to(device=device)


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    raise NotImplementedError


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    return cross_entropy(inputs, targets)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    return gradient_clipping(parameters=parameters, max_l2_norm=max_l2_norm)

from cs336_basics.optimizer import *

def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    return get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate,
                                  warmup_iters, cosine_cycle_iters)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    save_checkpoint(model, optimizer, iteration, out)


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    return load_checkpoint(src, model, optimizer)

# class BPETokenizer:
#     def __init__(self, vocab, merges, special_tokens=None):
#         self.vocab = vocab
#         self.reverse_vocab = {v: k for k, v in vocab.items()}
#         self.merges = merges

#         # if on token is fully contained by another, should be ignored
#         # special_tokens.sort(key = lambda x: -len(x))
#         # for i in range(len(special_tokens) - 1, -1, -1):
#         #     for j in range(i - 1, -1, -1):
#         #         if special_tokens.i
#         self.special_tokens = special_tokens
        
#     def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
#         pass

#     def encode(self, text: str) -> list[int]:
#         # split by special-tokens
#         if self.special_tokens:
#             # https://stackoverflow.com/questions/4998629/split-string-with-multiple-delimiters-in-python
#             regex_pattern = '|'.join(map(re.escape, self.special_tokens))
#             content_list = re.split(regex_pattern, text)
#             special_tokens_matched = [m.group() for m in re.finditer(regex_pattern, text)]
#             special_tokens_matched_bytes = [m.encode('utf-8') for m in special_tokens_matched]
#         else:
#             content_list = [text]

#         # represent each pre-token as byte sequeces
#         text_bytes_list = []
#         PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
#         for content in content_list:
#             text_bytes_list.append(
#                 [uni_to_bytes_list(pretoken.group()) for pretoken in re.finditer(PAT, content)]
#             )
#         # merge accroriding to `self.merges`
#         for tokens_bytes_list in  text_bytes_list: # 一段话 / 文档 的列表
#             for doc_index, doc_bytes_list in enumerate(tokens_bytes_list): # 一组pretoken的列表 in 一段话/文档
#                 # a token's bytes list
#                 new_bytes_list = doc_bytes_list[:]
                
#                 for merge in self.merges:
#                     process_idx = 0
#                     while process_idx < len(new_bytes_list) - 1:
#                         current_byte, next_byte = new_bytes_list[process_idx], new_bytes_list[process_idx + 1]
#                         if current_byte == merge[0] and next_byte == merge[1]:
#                             new_bytes_list[process_idx] = merge[0] + merge[1]
#                             new_bytes_list[process_idx + 1] = -100
#                             process_idx += 2
#                         else:
#                             process_idx += 1
#                     for i in range(len(new_bytes_list) - 1, -1, -1):
#                         if new_bytes_list[i] == -100:
#                             new_bytes_list.pop(i)
#                 tokens_bytes_list[doc_index] = new_bytes_list
        
#         text_encoding = []
#         for tokens_bytes_list in text_bytes_list: # 一段话 / 文档 的列表
#             seq_encoding = []
#             for doc_index, doc_bytes_list in enumerate(tokens_bytes_list): # 一组pretoken的列表 in 一段话/文档
#                 # a token's bytes list
#                 pretoken_bytes_encoding = []
#                 for _, ele in enumerate(doc_bytes_list):
#                     pretoken_bytes_encoding.append(self.reverse_vocab.get(ele))
#                 seq_encoding.append(pretoken_bytes_encoding)
#             text_encoding.append(seq_encoding)
        
#         return_indices = []
#         for idx, outer_list in enumerate(text_encoding):
#             for seq_index, seq in enumerate(outer_list):
#                 return_indices.extend(seq)
#             if idx < len(text_encoding) - 1:
#                 return_indices.append(
#                     self.reverse_vocab.get(special_tokens_matched_bytes[idx])
#                 )
                
#         # return ids from that
#         return return_indices

#     def encode_iterable(self, iterable: Iterable[str]):
#         for i in iterable:
#             encoded_list = self.encode(i)
#             for j in encoded_list:
#                 yield j

#     def decode(self, ids: list[int]) -> str:
#         bytes_list = [self.vocab.get(id) for id in ids]
#         final_bytes_string = b""
#         for b in bytes_list:
#             final_bytes_string += b
#         return final_bytes_string.decode('utf-8', errors='replace')

# def get_tokenizer(
#     vocab: dict[int, bytes],
#     merges: list[tuple[bytes, bytes]],
#     special_tokens: list[str] | None = None,
# ) -> Any:
#     """Given a vocabulary, a list of merges, and a list of special tokens,
#     return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

#     Args:
#         vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
#             to bytes (token bytes)
#         merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
#             representing that <token1> was merged with <token2>.
#             Merges are ordered by order of creation.
#         special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
#             be split into multiple tokens, and will always be kept as a single token.

#     Returns:
#         A BPE tokenizer that uses the provided vocab, merges, and special tokens.
#     """
#     return BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)


# def is_subtuple(curr_ele, nxt_ele, the_tuple):
#     subtupe_indices = []

#     i = 0
#     while i < len(the_tuple) - 1:
#         if the_tuple[i] == curr_ele and the_tuple[i+1] == nxt_ele:
#             subtupe_indices.append(i)
#             i += 2
#         else:
#             i += 1
#     return subtupe_indices

# from collections import defaultdict
#     # uni_to_bytes_list = lambda x: 
# def uni_to_bytes_list(x, encoding = "utf-8"):
#     return [bytes([item]) for item in x.encode(encoding=encoding)]

# def read_buffer_multiprocess_util(fnmae, start_boundary, end_boundary, special_tokens, pretoken_voc_pattern):
#     pretoken_freq_counter = defaultdict(int)
#     start, end = start_boundary, end_boundary
#     PAT = pretoken_voc_pattern
#     mpt1 = time.perf_counter()
#     with open(fnmae, mode="rb") as f:
#         print(f"reading {start} - {end}")
#         mp_open = time.perf_counter()
#         f.seek(start)
#         chunk = f.read(end - start).decode("utf-8", errors="ignore")
#         mp_read = time.perf_counter()

#         # Run pre-tokenization on your chunk and store the counts for each pre-token
#         content_list = re.split("|".join(special_tokens), chunk)
#         for content in content_list:
#             content_encoded = content
#             for pretoken in re.finditer(PAT, content_encoded):
#                 pretoken_freq_counter[tuple(uni_to_bytes_list(pretoken.group()))] += 1
#         mp_counter = time.perf_counter()
#     print(f"open cost: {mp_open - mpt1}, read_cost: {mp_read - mp_open}, counter cost: {mp_counter - mp_read}")
#     # result_queue.put(pretoken_freq_counter)
#     return pretoken_freq_counter

import multiprocessing
from multiprocessing import Pool
import cProfile
from pathlib import Path


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    # BPE Tokenizer Training

    # Pre-tokenization

    # Compute BPE Merges

    # Special Tokens
    DEBUG = True
    encoding = "utf-8"
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    input_file_path = Path(input_path)
    input_file_path_Gsize = input_file_path.stat().st_size / (1024 * 1024 * 1024)
    num_process = int(input_file_path_Gsize * 5) +  1 # 0.2G 1 process
    is_small_file = input_file_path_Gsize < 0.2 # 0.2G small file # by profile, communicate cost 0.2s, 200M file processing time 0.2s
    print(f"{input_file_path}: size: {input_file_path_Gsize}, is_small_file: {is_small_file} num_process: {num_process}")

    protokeniziation_start_time = time.time()
    with open(file=input_path, mode = "rb") as f:
        boundaries = find_chunk_boundaries(f, num_process * 20, split_special_token=[t.encode('utf-8') for t in special_tokens][0])
        if DEBUG: print(f"boundarys: {boundaries}")

        pretoken_freq_counter = defaultdict(int)
        
        args_list = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if DEBUG: print(f"reading {start} - {end}")
            args=[input_path, start, end, special_tokens, PAT]
            args_list.append(args)
        if is_small_file:
            for args in args_list:
                start, end = args[1:3]
                f.seek(start)
                chunk = f.read(end - start).decode("utf-8", errors="ignore")            
                # Run pre-tokenization on your chunk and store the counts for each pre-token
                content_list = re.split("|".join(special_tokens), chunk)
                for content in content_list:
                    for pretoken in re.finditer(PAT, content):
                        pretoken_freq_counter[tuple(uni_to_bytes_list(pretoken.group()))] += 1
        else:
            p_t1 = time.perf_counter()
            with Pool(processes=num_process) as pool:
                results = pool.starmap(read_buffer_multiprocess_util, args_list)
            p_t2 = time.perf_counter()
            for tmp_counter in results:
                for k, v in tmp_counter.items():
                    pretoken_freq_counter[k] += v
            p_t3 = time.perf_counter()
            print(f"process cost: {p_t2 - p_t1}, agg_cost: {p_t3 - p_t2}")

    end_protokenization_time = time.time()
    if DEBUG: print(len(pretoken_freq_counter), f"protokenization cost time: {end_protokenization_time - protokeniziation_start_time}s")
    for idx, (k, v) in enumerate(pretoken_freq_counter.items()):
        if DEBUG: print(idx, k, v)
        if idx > 5:
            break
    vocabulary = {}
    for idx, token in enumerate(special_tokens):
        vocabulary[idx] = token.encode(encoding=encoding)
    for idx in range(256):
        vocabulary[idx + len(special_tokens)] = bytes([idx])
        # vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes)

    merges = []
    vocabulary_size = len(vocabulary)
    for new_token_idx in range(vocab_size - vocabulary_size):
        if DEBUG: print(f"==========geneerating {new_token_idx}th token. vocabulary_size: {vocabulary_size}, vocab_size: {vocab_size}")
        pair_freq_counter = defaultdict(int)
        for idx, (k, v) in enumerate(pretoken_freq_counter.items()):
            for key_element_idx in range(len(k) - 1):
                current_key_element, next_key_element = k[key_element_idx], k[key_element_idx+1]
                pair_freq_counter[(current_key_element, next_key_element)] += v
        for idx, (k, v) in enumerate(pair_freq_counter.items()):
            if DEBUG: print(idx, k, v)
            if idx > 5:
                break
        max_pair_element, max_pair_freq = [], 0
        for idx, (k, v) in enumerate(pair_freq_counter.items()):
            if v > max_pair_freq:
                max_pair_element = [k]
                max_pair_freq = v
            elif v == max_pair_freq:
                max_pair_element.append(k)
                max_pair_freq = v
        if DEBUG: print("max pair informatoion: ", max_pair_freq, max_pair_element)
        to_be_merged_pair = max(max_pair_element)
        # merges.append([s.encode(encoding=encoding) for s in to_be_merged_pair])
        merges.append(tuple(s for s in to_be_merged_pair))
        vocabulary[vocabulary_size + new_token_idx] = to_be_merged_pair[0] + to_be_merged_pair[1]

        # get new pretoken_freq_counter
        new_pretoken_counter = {}
        for idx, (k, v) in enumerate(pretoken_freq_counter.items()):
            subtuple_indices = is_subtuple(to_be_merged_pair[0], to_be_merged_pair[1], k)
            if len(subtuple_indices) > 0:
                keys = list(k)
                for subtuple_idx in subtuple_indices[::-1]:
                    keys.pop(subtuple_idx)
                    # keys[subtuple_idx] = "".join(to_be_merged_pair)
                    keys[subtuple_idx] =  to_be_merged_pair[0] + to_be_merged_pair[1]
                new_pretoken_counter[tuple(keys)] = v
                if idx <= 1:
                    print(f"replacing: {k}, pair: {to_be_merged_pair} -> {tuple(keys)}")
            else:
                new_pretoken_counter[k] = v
        pretoken_freq_counter = new_pretoken_counter
    
    import pickle

    vocab_fname = f"data/bpe_encodings/{input_file_path.stem}_vocab_size_{vocab_size}.vocab.pkl"
    merges_fname = f"data/bpe_encodings/{input_file_path.stem}_vocab_size_{vocab_size}.merges.pkl"
    print(f"Save voc: {vocab_fname}, merges: {merges_fname}")
    with open(vocab_fname, "wb") as wf:
        pickle.dump(vocabulary, wf)
    with open(merges_fname, "wb") as wf:
        pickle.dump(merges, wf)

    return (vocabulary, merges)


if __name__=="__main__":
    # Train
    # input_path="/Users/jinlong.li2/Documents/assignment1-basics/tests/fixtures/tinystories_sample_5M.txt"
    # # input_path="/Users/jinlong.li2/Documents/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    
    # vocab, merges = run_train_bpe(
    #     input_path=input_path,
    #     vocab_size=1000,
    #     special_tokens=["<|endoftext|>"],
    # )

    # input_path="/Users/jinlong.li2/Documents/assignment1-basics/tests/fixtures/corpus.en"
    # # input_path = FIXTURES_PATH / "corpus.en"
    # start_time = time.time()
    # _, _ = run_train_bpe(
    #     input_path=input_path,
    #     vocab_size=500,
    #     special_tokens=["<|endoftext|>"],
    # )
    # end_time = time.time()
    # assert end_time - start_time < 1.5, f"start_time: {start_time}, end_time: {end_time}"


    start_time = time.time()
    input_path="/Users/jinlong.li2/Documents/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    vocab, merges = run_train_bpe(
        input_path=input_path,
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
    end_time = time.time()
    print(f"==== Time Cost: {end_time - start_time}")

