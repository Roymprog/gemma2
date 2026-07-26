
# # Setup

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gemma-build")


# I want to create a new pytorch model to build a model using loaded weights from huggingface. I want to understand what an LLM looks like under the hood. Use a small open weights model like gemma?


# 1. I'm familiar with the concepts, but don't have much experience using pytorch



# Good to know! And what about question 2 — are you more interested in **exploring** the existing weights (poking around the tensors to see what's there), or **rebuilding** the architecture from scratch so you can actually run it?
# 
# Both are great learning paths but they're quite different projects!


# I'm interested in building the architecture



# Excellent choice — it's the most educational path!
# 
# Here's the plan we'll follow:
# 
# 1. Download the Gemma weights from Hugging Face (just the config + tensors, no need to use their model class)
# 2. Inspect the config to understand the architecture
# 3. Build each component from scratch: `Embedding`, `RMSNorm`, `RotaryEmbedding`, `Attention`, `MLP`, `TransformerBlock`
# 4. Assemble them into a full model and load the weights
# 5. Run a forward pass to verify it works
# 
# Let's start with step 1. Do you have a Hugging Face account and access token? And do you have `transformers` and `huggingface_hub` installed? You can check with:
# 
# ```python
# !pip show transformers huggingface_hub
# ```



#> Name: transformers
#> Version: 5.11.0
#> Summary: Transformers: the model-definition framework for state-of-the-art machine learning models in text, vision, audio, and multimodal models, for both inference and training.
#> Home-page: https://github.com/huggingface/transformers
#> Author: The Hugging Face team (past and future) with the help of all our contributors (https://github.com/huggingface/transformers/graphs/contributors)
#> Author-email: transformers@huggingface.co
#> License: Apache 2.0 License
#> Location: /app/data/.local/lib/python3.12/site-packages
#> Requires: huggingface-hub, numpy, packaging, pyyaml, regex, safetensors, tokenizers, tqdm, typer
#> Required-by: 
#> ---
#> Name: huggingface_hub
#> Version: 1.17.0
#> Summary: Client library to download and publish models, datasets and other repos on the huggingface.co hub
#> Home-page: https://github.com/huggingface/huggingface_hub
#> Author: Hugging Face, Inc.
#> Author-email: julien@huggingface.co
#> License: Apache-2.0
#> Location: /usr/local/lib/python3.12/site-packages
#> Requires: click, filelock, fsspec, hf-xet, httpx, packaging, pyyaml, tqdm, typer, typing-extensions
#> Required-by: tokenizers, transformers


# Why does this not work?



# `transformers` isn't installed — let's fix that:
# 
# ```python
# !pip install transformers -q
# ```




# I have both packages installed now



# Both packages are already installed (the first `pip show` confirmed it) — so you're good to go!
# 
# Next step: let's download the Gemma config and weights. We'll use `gemma-2-2b` — it's small enough to be manageable but representative of modern LLM architecture.
# 
# First, do you have a Hugging Face account and have you accepted the Gemma license at https://huggingface.co/google/gemma-2-2b? You'll need an access token to download it.


# I have access to the model and do have an access token



# Let's download just the config first to inspect the architecture before touching any weights. Run this:
# 
# ```python
# from huggingface_hub import hf_hub_download
# import json
# 
# config_path = hf_hub_download("google/gemma-2-2b", "config.json")
# with open(config_path) as f:
#     config = json.load(f)
# config
# ```


from huggingface_hub import login
log.info("Authenticating with Hugging Face (paste your token when prompted)...")
login()  # paste your token when prompted
log.info("Hugging Face login complete")


# ```python
# from huggingface_hub import hf_hub_download
# import json
# 
# config_path = hf_hub_download("google/gemma-2-2b", "config.json")
# with open(config_path) as f:
#     config = json.load(f)
# config
# ```



# Go ahead and run that in a code cell — then paste the output (the config dict) here so we can look at the architecture together and figure out what each parameter means.


from huggingface_hub import hf_hub_download
import json

log.info("Downloading google/gemma-2-2b config.json...")
config_path = hf_hub_download("google/gemma-2-2b", "config.json")
with open(config_path) as f:
    config = json.load(f)
log.info(
    "Config loaded: %d layers, hidden_size=%d, num_heads=%d, kv_heads=%d, vocab_size=%d",
    config["num_hidden_layers"],
    config["hidden_size"],
    config["num_attention_heads"],
    config["num_key_value_heads"],
    config["vocab_size"],
)
config

#> {'architectures': ['Gemma2ForCausalLM'],
#>  'attention_bias': False,
#>  'attention_dropout': 0.0,
#>  'attn_logit_softcapping': 50.0,
#>  'bos_token_id': 2,
#>  'cache_implementation': 'hybrid',
#>  'eos_token_id': 1,
#>  'final_logit_softcapping': 30.0,
#>  'head_dim': 256,
#>  'hidden_act': 'gelu_pytorch_tanh',
#>  'hidden_activation': 'gelu_pytorch_tanh',
#>  'hidden_size': 2304,
#>  'initializer_range': 0.02,
#>  'intermediate_size': 9216,
#>  'max_position_embeddings': 8192,
#>  'model_type': 'gemma2',
#>  'num_attention_heads': 8,
#>  'num_hidden_layers': 26,
#>  'num_key_value_heads': 4,
#>  'pad_token_id': 0,
#>  'query_pre_attn_scalar': 256,
#>  'rms_norm_eps': 1e-06,
#>  'rope_theta': 10000.0,
#>  'sliding_window': 4096,
#>  'torch_dtype': 'float32',
#>  'transformers_version': '4.42.4',
#>  'use_cache': True,
#>  'vocab_size': 256000}


# # Explore transformer (Gemma-2-2b)


# I have authenticated to HF and loaded weights



# The config loaded successfully. Let's read the key numbers that define the architecture:
# 
# | Parameter | Value | Meaning |
# |---|---|---|
# | `hidden_size` | 2304 | Size of every token's representation vector |
# | `num_hidden_layers` | 26 | Number of transformer blocks stacked |
# | `num_attention_heads` | 8 | Query heads in attention |
# | `num_key_value_heads` | 4 | Key/value heads (grouped-query attention) |
# | `head_dim` | 256 | Size of each attention head |
# | `intermediate_size` | 9216 | Hidden size inside the MLP |
# | `vocab_size` | 256000 | Number of tokens in the vocabulary |
# 
# A couple of interesting things to notice:
# - There are **8 query heads but only 4 KV heads** — this is called *Grouped Query Attention (GQA)*, a memory-saving trick
# - There's `attn_logit_softcapping` — a Gemma 2 specific feature that caps attention scores
# 
# Before we start building, does anything here surprise you or do you want to understand any of these numbers better?


# Please explain to me the num_hidden_lyaers, num_attention_heads, num_key_value_heads and head_dim. Show me using an architectural picture of a transformer



# Sure! Let's build up the picture in two parts.
# 
# ---
# 
# **The big picture: stacked layers**
# 
# `num_hidden_layers = 26` means we stack 26 identical "transformer blocks":
# 
# ```
# Token Embeddings
#        ↓
#  ┌─────────────┐
#  │  Block 1    │
#  └─────────────┘
#        ↓
#  ┌─────────────┐
#  │  Block 2    │
#  └─────────────┘
#        ↓
#       ...  ×26 total
#        ↓
#  ┌─────────────┐
#  │  Block 26   │
#  └─────────────┘
#        ↓
#   Output logits
# ```
# 
# Each block sees a vector of size `hidden_size=2304` for every token, and outputs the same size.
# 
# ---
# 


# Great diagram! Here's what it shows:
# 
# **Query heads (green, left side)**
# Each token gets projected into **8 different "query" vectors**, each of size 256. Think of each query head as asking a different *question* about the input — "what's nearby?", "what's the subject?", etc. Since there are 8 heads × 256 dims = 2048 ≈ 2304, they together cover the full hidden representation.
# 
# **KV heads (colored, right side)**
# The Keys and Values are only computed **4 times** instead of 8. Each KV head is *shared* by 2 Q heads (notice pairs of arrows pointing to the same KV head). This is the GQA trick — the Keys/Values are the "memory" being looked up, and sharing them saves compute and memory with little loss in quality.
# 
# **The flow**
# 1. Input (2304-dim vector per token) → split into Q, K, V projections
# 2. Each Q head attends to its paired KV head → produces a 256-dim result
# 3. All 8 results (8 × 256 = 2048) are concatenated and projected back to 2304 → Output
# 
# **Why does `head_dim = 256` matter?**
# It controls how much each head can "think about". Larger head dim = richer per-head representations, but more compute.
# 
# Does this make sense? Any part you'd like to dig deeper into before we start coding the attention mechanism?

# Why don't we use 9 heads, but 8 heads and a linear projection?


# Really nice intuition to question that! Here are two reasons:
# 
# **1. Flexibility in hidden size**
# The hidden size (2304) doesn't have to be divisible by the head dim (256) in a convenient way. With 9 heads you'd get 9×256 = 2304 exactly — but then you lose the freedom to choose `hidden_size` and `num_heads` independently. The linear projection lets the architects tune both separately.
# 
# **2. The projection adds expressive power**
# Even if the sizes happened to match perfectly, the `o_proj` weight matrix lets the model *mix* information across heads. Without it, the heads are completely independent — with it, the model can learn cross-head interactions. That's a meaningful extra capability.
# 
# In practice, most modern LLMs always include this projection for exactly these reasons.
# 
# Does that make sense? Ready to start coding the attention module?


# Is the dimension of key/value heads always the same as the query heads?



# Great question! In most modern LLMs (including Gemma 2), yes — the `head_dim` is the same for Q, K, and V. This keeps the dot-product attention math clean:
# 
# ```
# scores = Q @ K.T  # both are (head_dim,) vectors → scalar score
# ```
# 
# For this to work, Q and K **must** have the same dimension. V can technically differ, but in practice almost nobody does this.
# 
# There is one notable exception: some research models use different dims for K vs V to save memory, but it's rare and you won't encounter it in mainstream models.
# 
# Shall we start writing the attention module now?


# Why aren't all query attention heads connected to all key/value heads? Aren't we losing information by not connecting query head 8 with KV head 1, for example?



# Really sharp observation! You're right that information isn't shared across groups — and yes, in theory you *are* giving up some expressivity compared to full attention (where every Q head sees every K/V head).
# 
# But here's the key insight: **the Q and K/V projections are learned**. So the model learns to pack the right information into each KV head so that its paired Q heads can find what they need. The network adapts to the constraint.
# 
# The tradeoff is deliberate:
# - **Full attention (MHA)**: maximum expressivity, but K/V memory scales with `num_heads`
# - **GQA**: slightly less expressivity, but K/V memory scales with `num_kv_heads` — a big win at inference time when you're caching K/V for long sequences
# 
# Empirically, GQA models perform almost identically to full attention models of the same size. The loss of expressivity turns out to be small in practice.
# 
# Does that satisfy your intuition, or does it still feel like something is being lost?


# Yes, can you give me a conceptual explanation of query and key/value heads. Something simple to understand them?



# Sure! Here's a simple analogy:
# 
# **Think of attention like a library search.**
# 
# - The **Query** is your *search request* — "I'm looking for books about medieval history."
# - The **Keys** are the *index cards* on each book — a short summary of what that book contains.
# - The **Values** are the *actual books* — the full content you retrieve if there's a match.
# 
# Attention works by comparing your Query against all the Keys, finding the best matches, then returning a weighted mix of the corresponding Values.
# 
# **So what are the multiple heads for?**
# 
# Each head asks a *different kind of question* simultaneously:
# - Head 1 might look for *syntactic* relationships ("what is the subject of this verb?")
# - Head 2 might look for *positional* relationships ("what came just before this word?")
# - Head 3 might look for *semantic* relationships ("what words have similar meaning?")
# 
# No head is told what to look for — they learn it from data.
# 
# **And GQA?**
# 
# With grouped query attention, some heads share the same "library index" (KV), but each still asks its own unique question (Q). The shared index is just efficient storage — the questions remain distinct.
# 
# Does that feel intuitive? Want to go a step further and look at the math before we code it?


# # LLM coding


# ## Attention module


# ### Q, K, V, O projections


# Let's start coding the attention module



# Let's build it up piece by piece. The attention module needs a few components — let's tackle them in order:
# 
# 1. **Linear projections** (Q, K, V, O matrices)
# 2. **Rotary Position Embeddings (RoPE)** — how Gemma encodes position
# 3. **The attention computation itself** (scaled dot-product + softmax)
# 4. **Output projection**
# 
# Let's start with the skeleton. Try creating a new code cell with just the class definition and `__init__`:
# 
# ```python
# import torch
# import torch.nn as nn
# 
# class GemmaAttention(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.hidden_size = config['hidden_size']          # 2304
#         self.num_heads = config['num_attention_heads']    # 8
#         self.num_kv_heads = config['num_key_value_heads'] # 4
#         self.head_dim = config['head_dim']                # 256
# ```
# 
# Once you've got that running, think about this question before the next step: **how many Q, K, and V projection matrices do we need, and what should their input/output dimensions be?**


# We need 8 query projection matrices, 4 key and 4 head projection matrices. We also need a linear projection matrics o_proj. The input and output dimensions are is 2304.



# Almost! You're right about the counts and the `o_proj`, but we actually use **one combined projection matrix** for Q, one for K, and one for V — rather than separate matrices per head. It's equivalent but much more efficient.
# 
# So we need:
# - `q_proj`: `hidden_size → num_heads × head_dim` = 2304 → 2048
# - `k_proj`: `hidden_size → num_kv_heads × head_dim` = 2304 → 1024
# - `v_proj`: `hidden_size → num_kv_heads × head_dim` = 2304 → 1024
# - `o_proj`: `num_heads × head_dim → hidden_size` = 2048 → 2304
# 
# Notice `q_proj` output is **2048 not 2304** — can you see why?
# 
# Try adding those four `nn.Linear` layers to the `__init__` (with `bias=False` — Gemma doesn't use biases in attention).


# q_proj output is 2048, because we use the grouped query attention combining two query heads with each key-value head



# Almost there, but not quite! The 2048 is actually simpler than that — it's just:
# 
# ```
# num_heads × head_dim = 8 × 256 = 2048
# ```
# 
# The reason it's *not* 2304 is that after all 8 heads do their work, we concatenate them (8 × 256 = 2048) and *then* the `o_proj` maps back up to 2304. The GQA grouping doesn't affect the Q projection size.
# 
# Now try adding the four `nn.Linear` layers to your `__init__`!


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)



### Explore linear layer



#> ````python
#> def Linear(
#>     in_features:int, out_features:int, bias:bool=True, device:NoneType=None, dtype:NoneType=None
#> )->None:
#> 
#> ````
#> 
#> 
#> 
#> ````
#> Applies an affine linear transformation to the incoming data: :math:`y = xA^T + b`.
#> 
#> This module supports :ref:`TensorFloat32<tf32_on_ampere>`.
#> 
#> On certain ROCm devices, when using float16 inputs this module will use :ref:`different precision<fp16_on_mi200>` for backward.
#> 
#> Args:
#>     in_features: size of each input sample
#>     out_features: size of each output sample
#>     bias: If set to ``False``, the layer will not learn an additive bias.
#>         Default: ``True``
#> 
#> Shape:
#>     - Input: :math:`(*, H_\text{in})` where :math:`*` means any number of
#>       dimensions including none and :math:`H_\text{in} = \text{in\_features}`.
#>     - Output: :math:`(*, H_\text{out})` where all but the last dimension
#>       are the same shape as the input and :math:`H_\text{out} = \text{out\_features}`.
#> 
#> Attributes:
#>     weight: the learnable weights of the module of shape
#>         :math:`(\text{out\_features}, \text{in\_features})`. The values are
#>         initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
#>         :math:`k = \frac{1}{\text{in\_features}}`
#>     bias:   the learnable bias of the module of shape :math:`(\text{out\_features})`.
#>             If :attr:`bias` is ``True``, the values are initialized from
#>             :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
#>             :math:`k = \frac{1}{\text{in\_features}}`
#> 
#> Examples::
#> 
#>     >>> m = nn.Linear(20, 30)
#>     >>> input = torch.randn(128, 20)
#>     >>> output = m(input)
#>     >>> print(output.size())
#>     torch.Size([128, 30])
#> ````
#> 
#> 
#> 
#> **File:** `/usr/local/lib/python3.12/site-packages/torch/nn/modules/linear.py`
#> 
#> **Type:** type


# How to get the signature of nn.Linear?



# ```python
# ?nn.Linear
# ```
# 
# or
# 
# ```python
# help(nn.Linear)
# ```


# ### Verify


# Does my Gemma model init look correct?



# Almost! Two small issues:
# 
# 1. **Wrong names** — in Gemma the projections are called `q_proj`, `k_proj`, `v_proj`, `o_proj` (matters when loading weights later)
# 2. **Missing `bias=False` on `o_proj`** — Gemma has no biases in attention
# 
# Everything else looks great — the dimensions are all correct!


# I fixed the model init, is it correct now?



# Yes, that looks correct! The four projections are right:
# 
# - `q_proj`: 2304 → 2048 ✅
# - `k_proj`: 2304 → 1024 ✅
# - `v_proj`: 2304 → 1024 ✅
# - `o_proj`: 2048 → 2304, `bias=False` ✅
# 
# Ready to move on to the `forward` method?


# Yes



# The `forward` method receives a tensor `x` of shape `(batch, seq_len, hidden_size)` and needs to:
# 
# 1. Project `x` into Q, K, V
# 2. Reshape into heads
# 3. Apply RoPE (rotary position embeddings)
# 4. Compute attention scores
# 5. Apply output projection
# 
# Let's start with step 1. Can you write the first few lines of `forward` that compute `q`, `k`, `v` by passing `x` through the three projection layers?


# ### Forward


# Whats the type of x?



# `x` is a `torch.Tensor` of shape `(batch_size, seq_len, hidden_size)` — so for Gemma, the last dimension is 2304.
# 
# For example, processing a batch of 2 sentences each 10 tokens long would give shape `(2, 10, 2304)`.



#> ````python
#> def Tensor(
#>     args:VAR_POSITIONAL, kwargs:VAR_KEYWORD
#> ):
#> 
#> ````
#> 
#> 
#> 
#> ````
#> <no docstring>
#> ````
#> 
#> 
#> 
#> **File:** `/usr/local/lib/python3.12/site-packages/torch/__init__.py`
#> 
#> **Type:** _TensorMeta


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        


# Is this what passing x through the projections looks like?



# Almost! One bug: `forward` is missing `self` as the first parameter:
# 
# ```python
# def forward(self, x: torch.Tensor):
# ```
# 
# Everything else is correct — the three projections look good!


# Cool, what's next?



# Step 2: reshape Q, K, V into separate heads.
# 
# Right now `q` has shape `(batch, seq_len, 2048)`. We need to split that last dimension into `(num_heads, head_dim)` so each head can operate independently.
# 
# Can you think of which PyTorch operations would reshape and then rearrange those dimensions?


# I'm not too familiar with the pytorch SDK. What function can reshape tensors?



# The main ones are:
# 
# - `tensor.view(new_shape)` — reshapes without copying data (most efficient)
# - `tensor.reshape(new_shape)` — like `view` but more flexible (copies if needed)
# 
# For example:
# ```python
# q.view(batch, seq_len, self.num_heads, self.head_dim)
# ```
# 
# After that you'd also want `tensor.transpose(dim1, dim2)` to reorder dimensions. Can you figure out which two dimensions to swap to get shape `(batch, num_heads, seq_len, head_dim)`?


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        batch_size = x.size(dim=0)
        seq_len = x.size(dim=1)
        q = (self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
            )
        k = (self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )
        v = (self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )


# I have respaces q, k, and v. Is it correct?



# That's correct! All three have the right shapes:
# 
# - `q`: `(batch, 8, seq_len, 256)` ✅
# - `k`: `(batch, 4, seq_len, 256)` ✅
# - `v`: `(batch, 4, seq_len, 256)` ✅
# 
# Next step is step 3: **RoPE (Rotary Position Embeddings)**. This rotates the Q and K vectors based on their position in the sequence, so the model knows which token is where. Before we code it — have you encountered the idea of positional embeddings before?


# ### RoPE (Rotational Position Encoding)


# Yes, I know the concept of positional encoding



# Great! So you know that transformers don't inherently understand token order — they need position information injected somehow.
# 
# RoPE is a particularly elegant approach. Instead of *adding* a position vector (like sinusoidal encodings), it **rotates** the Q and K vectors. The rotation angle increases with position, so tokens at different positions get rotated by different amounts. This means attention scores naturally encode relative position — similar positions rotate similarly.
# 
# The core idea is:
# 1. Split each head's 256-dim vector into **128 pairs**
# 2. Rotate each pair by an angle that depends on position and the pair index
# 
# Want to try implementing the rotation, or would you like to see the math first?


# Please elaborate on the core idea. Why split the head vector into 128 pairs?



# Great question! The key idea is that RoPE works on **2D planes** — each pair of dimensions defines a 2D plane, and rotation is a natural operation in 2D.
# 
# Think of it this way: a 256-dim vector lives in 256-dimensional space, which is hard to visualize. But if you group it into 128 pairs, each pair is just a point on a 2D plane. And rotating a point in 2D is simple:
# 
# ```
# [x']   [cos(θ)  -sin(θ)] [x]
# [y'] = [sin(θ)   cos(θ)] [y]
# ```
# 
# So each pair gets rotated by its own angle θ, and different pairs use different **frequencies** — the first pairs rotate slowly (low frequency, captures long-range patterns), and later pairs rotate quickly (high frequency, captures short-range patterns).
# 
# This frequency variation across pairs is what lets RoPE capture both nearby and far-away token relationships simultaneously.
# 
# Does that make sense? Want to see how the rotation angles are computed?


# How do the pairs in the K, V, and Q vectors capture token relationships? How are they not lost?



# Great question! Let's break it into two parts:
# 
# **How do the pairs capture relationships?**
# 
# When we compute attention, we take the dot product of Q (query) and K (key):
# 
# ```
# score = Q · K
# ```
# 
# If both Q and K have been rotated by their positions, the dot product becomes:
# 
# ```
# score = Q · K rotated by (θ_position_q - θ_position_k)
# ```
# 
# That difference of angles encodes the **relative position** between the two tokens. So the attention score naturally reflects *how far apart* the tokens are — not just their content.
# 
# **Why isn't information lost?**
# 
# Rotation is a **lossless operation** — it preserves the magnitude (length) of the vector. You're just spinning it around, not shrinking or discarding anything. After attention computes scores and gathers values, the model can still read all the information back.
# 
# The key insight is that rotation is applied to Q and K *before* the dot product — it shapes *how tokens attend to each other*, not what information they carry. The V vectors (the actual content retrieved) aren't rotated at all!
# 
# Does that help clarify? Ready to look at the rotation angle computation?


# So, rotation is not applied to value vectors, right?



# Correct! Only Q and K are rotated. V stays as-is — it's the "content" that gets retrieved, so it doesn't need position information.
# 
# Want to move on to computing the rotation angles?


# Yes, lets continue to the computation



# The rotation angles come from two ingredients:
# 
# **1. Position** — each token has a position `p` (0, 1, 2, ... up to `seq_len`)
# 
# **2. Frequency** — each pair index `i` (from 0 to 127) gets its own frequency:
# 
# ```
# freq_i = 1 / (10000 ^ (2*i / head_dim))
# ```
# 
# So pair 0 has frequency ≈ 1 (rotates slowly), and pair 127 has a much higher frequency (rotates quickly).
# 
# The angle for pair `i` at position `p` is simply:
# 
# ```
# θ_{i,p} = p × freq_i
# ```
# 
# Then we compute `cos(θ)` and `sin(θ)` for each pair, and apply the 2D rotation matrix to each pair of Q and K dimensions.
# 
# Want to try writing the frequency computation yourself, or would you like to see a small code snippet first?


# Show me a small code snippet



# Here's the frequency computation:
# 
# ```python
# half_dim = self.head_dim // 2  # 128
# freqs = 1.0 / (10000 ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
# ```
# 
# This gives you a vector of 128 frequencies. Next you'd multiply by positions and compute `cos`/`sin`. Want to try that part yourself?


# Where does 10000 come from?



# It's a hyperparameter from the original RoPE paper — it controls the **range** of frequencies. With 10000:
# 
# - The lowest-frequency pair completes a full rotation every ~10000 positions
# - The highest-frequency pair completes a rotation every few positions
# 
# This gives a wide spectrum that covers both short-range and long-range relationships. You could use a different number, but 10000 has been empirically validated across many models and just stuck. Gemma 2 actually uses a slightly modified version with `rope_theta` in the config — want to check what value it uses?


# Please check its value



# The config is loaded in your kernel as the `config` variable. Try running:
# 
# ```python
# config['rope_theta']
# ```


config['rope_theta']

#> 10000.0


# Show me how to multiply positions and compute cos/sin



# Here's how to compute the angles and then `cos`/`sin`:
# 
# ```python
# # positions: 0, 1, 2, ... seq_len-1
# positions = torch.arange(seq_len, dtype=torch.float32)
# 
# # angles: (seq_len, half_dim) — each row is a position, each column is a pair
# angles = torch.outer(positions, freqs)
# 
# # cos and sin: same shape
# cos = angles.cos()
# sin = angles.sin()
# ```
# 
# The `torch.outer` product creates a matrix where `angles[p, i] = p × freq_i` — exactly what we need.
# 
# Next step is applying these to rotate Q and K. Want to try that, or see a snippet?


# Show that as well



# To rotate Q (and similarly K), you split each head's vector into even/odd pairs and apply the 2D rotation:
# 
# ```python
# # q shape: (batch, num_heads, seq_len, head_dim)
# # cos/sin shape: (seq_len, half_dim) → need to broadcast
# 
# # Split into even and odd indices
# q_even = q[..., 0::2]  # (batch, num_heads, seq_len, 128)
# q_odd  = q[..., 1::2]  # same shape
# 
# # Apply rotation
# q_rot_even = q_even * cos - q_odd * sin
# q_rot_odd  = q_even * sin + q_odd * cos
# 
# # Interleave back together
# q_rot = torch.stack([q_rot_even, q_rot_odd], dim=-1).flatten(-2)
# ```
# 
# The same applies to `k`. Notice V is untouched! Try adding this to your `forward` method — and think about how `cos`/`sin` need to be reshaped to broadcast correctly against `q`'s 4D shape.


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rope_theta = config['rope_theta']
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def _rotate(self, x: torch.Tensor):
        # Gemma uses the "half-split" RoPE convention: pair dim i with dim (i + head_dim/2),
        # not adjacent dims. cos/sin are computed once for half_dim, then duplicated so the
        # per-dim broadcast matches the concat([-x2, x1], ...) rotate_half operation.
        seq_len = x.size(dim=2)
        half_dim = self.head_dim // 2

        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)  # (seq_len, half_dim)

        emb = torch.cat([angles, angles], dim=-1)  # (seq_len, head_dim)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        rotated = torch.cat([-x2, x1], dim=-1)  # rotate_half
        return x * cos + rotated * sin

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        batch_size = x.size(dim=0)
        seq_len = x.size(dim=1)
        q_rot = self._rotate(self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
            )
        k_rot = self._rotate(self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )
        v = (self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )


# Does the forward method look right with the rotation this way?



# Really close! One bug: in `_rotate`, the input `x` has shape `(batch, num_heads, seq_len, head_dim)`, so `seq_len` is at `dim=2`, not `dim=1`:
# 
# ```python
# seq_len = x.size(dim=2)  # not dim=1
# ```
# 
# Everything else looks correct — the cos/sin broadcasting with two `unsqueeze(0)` calls matches the 4D shape nicely.


# I fixed the dimension, does it look good?



# Yes, that looks correct! The rotation is applied properly to both Q and K, and V is left untouched.
# 
# Next step: **GQA expansion**. Right now K and V have 4 heads but Q has 8. Before computing attention, we need to repeat each KV head to match. Can you think of which PyTorch operation would duplicate 4 heads into 8?


# ### Grouped Query Attention (GQA)


# No, please show me which method I can use



# You can use `torch.repeat_interleave`:
# 
# ```python
# k_expanded = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
# ```
# 
# This repeats each KV head consecutively — so KV head 1 becomes Q heads 1 & 2, KV head 2 becomes Q heads 3 & 4, and so on. The `dim=1` is the heads dimension.
# 
# Try adding this for both `k` and `v` after the rotation step!


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rope_theta = config['rope_theta']
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def _rotate(self, x: torch.Tensor):
        # Gemma uses the "half-split" RoPE convention: pair dim i with dim (i + head_dim/2),
        # not adjacent dims. cos/sin are computed once for half_dim, then duplicated so the
        # per-dim broadcast matches the concat([-x2, x1], ...) rotate_half operation.
        seq_len = x.size(dim=2)
        half_dim = self.head_dim // 2

        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)  # (seq_len, half_dim)

        emb = torch.cat([angles, angles], dim=-1)  # (seq_len, head_dim)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        rotated = torch.cat([-x2, x1], dim=-1)  # rotate_half
        return x * cos + rotated * sin

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        batch_size = x.size(dim=0)
        seq_len = x.size(dim=1)
        q_rot = self._rotate(self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
            )
        k_rot = self._rotate(self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )
        v = (self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )

        k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
        v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension


# Is the cell above correct?



# Yes, that's correct! After the expansion, `k_expanded` and `v_expanded` both have 8 heads matching `q_rot`.
# 
# Next step: **computing attention scores**. The formula is:
# 
# ```
# scores = Q @ K^T / sqrt(head_dim)
# ```
# 
# This gives shape `(batch, num_heads, seq_len, seq_len)`. Can you write that line?


# Should I import sqrt?



# You can use `math.sqrt` or just `self.head_dim ** 0.5` — no import needed. Up to you!


# What does T refer to in the method?



# It's the **transpose** operation — flipping the matrix so rows become columns. In PyTorch it's `.transpose(-2, -1)` or `.T`.
# 
# For K with shape `(batch, num_heads, seq_len, head_dim)`, transposing the last two dims gives `(batch, num_heads, head_dim, seq_len)`. That way the matrix multiply with Q produces `(batch, num_heads, seq_len, seq_len)` — a score for every pair of tokens.


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rope_theta = config['rope_theta']
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def _rotate(self, x: torch.Tensor):
        # Gemma uses the "half-split" RoPE convention: pair dim i with dim (i + head_dim/2),
        # not adjacent dims. cos/sin are computed once for half_dim, then duplicated so the
        # per-dim broadcast matches the concat([-x2, x1], ...) rotate_half operation.
        seq_len = x.size(dim=2)
        half_dim = self.head_dim // 2

        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)  # (seq_len, half_dim)

        emb = torch.cat([angles, angles], dim=-1)  # (seq_len, head_dim)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        rotated = torch.cat([-x2, x1], dim=-1)  # rotate_half
        return x * cos + rotated * sin

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        batch_size = x.size(dim=0)
        seq_len = x.size(dim=1)
        q_rot = self._rotate(self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
            )
        k_rot = self._rotate(self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )
        v = (self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )

        k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
        v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension

        scores = q_rot @ k_expanded.transpose(-2, -1) / self.head_dim ** 0.5 # -2, -1 transposes only those dimensions



# Like the cell above?



# Yes, that's correct! `scores` will have shape `(batch, 8, seq_len, seq_len)` — one attention score per pair of tokens per head.
# 
# Next steps are:
# 1. Apply **softmax** to convert scores into probabilities
# 2. Use the probabilities to weight the values: `output = softmax(scores) @ v_expanded`
# 3. Reshape and apply `o_proj`
# 
# One thing to note — Gemma 2 also has **logit softcapping** on attention scores (`attn_logit_softcapping: 50.0`), which clamps scores before softmax. Want to handle that, or keep it simple for now?


# Please elaborate more on the dimensions of the scores matrix



# Sure! Let's trace through the shapes step by step:
# 
# - `q_rot`: `(batch, 8, seq_len, 256)` — 8 query heads, each token has a 256-dim query vector
# - `k_expanded.transpose(-2, -1)`: `(batch, 8, 256, seq_len)` — same heads but flipped so head_dim is the "inner" dimension
# - `scores = q_rot @ k_expanded.T`: `(batch, 8, seq_len, seq_len)`
# 
# That final matrix is a **seq_len × seq_len grid** for each head. Each cell `[b, h, i, j]` answers:
# 
# > "How much should token `i` attend to token `j` in head `h` of batch `b`?"
# 
# So row `i` is token `i` looking at all other tokens, and column `j` is how much token `j` is being attended to.
# 
# For example, with `seq_len=10`, each head has a 10×10 grid — 100 attention scores. With 8 heads, that's 800 scores total per batch element.
# 
# Does that help visualize it?


# What size does batch control here?



# `batch` controls how many **independent sequences** are processed in parallel. For example:
# 
# - `batch=1`: processing one prompt at a time (typical for inference)
# - `batch=4`: processing 4 prompts simultaneously
# 
# Each sequence in the batch is completely independent — they don't attend to each other. So if `batch=4` and `seq_len=10`, you have 4 separate 10×10 attention grids per head, not one big 40×40 grid.
# 
# During training, larger batches mean more examples processed at once (faster but more memory). During inference, you'd typically use `batch=1`.


# If batches are independent, seq_len will be different for each. How do we make that work?



# Great question! In practice, sequences in a batch often have different lengths. There are two common solutions:
# 
# **1. Padding + masking** — pad shorter sequences with a special token (e.g. `<pad>`) up to the length of the longest one, so all sequences become `seq_len = max_len`. Then use an **attention mask** to tell the model to ignore the padded positions. The mask is typically a `(batch, 1, 1, seq_len)` tensor where real tokens get `0` and pad positions get `-inf` — so after softmax, pad positions get zero attention weight.
# 
# **2. No padding** — just use `batch=1` and process each sequence individually. Simple but slower for training.
# 
# The masking approach is what makes batched training efficient. Want to add a mask parameter to the `forward` method, or keep it simple for now and revisit later?


# ### Softmax


# Let's handle softcapping as well



# Softcapping is a smooth clamping function. Instead of hard-clipping values at a threshold, it uses `tanh`:
# 
# ```
# scores = c * tanh(scores / c)
# ```
# 
# where `c` is the softcapping value (50.0 for Gemma 2's attention). This prevents any single attention score from growing beyond ±50, while letting smaller scores pass through almost unchanged.
# 
# You'll need to store `self.attn_logit_softcapping` in `__init__` from `config['attn_logit_softcapping']`. Try adding both the init line and the softcapping line after computing scores!


# ```python
# import torch
# import torch.nn as nn
# 
# class GemmaAttention(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.attn_logit_softcapping = config['attn_logit_softcapping']
#         self.rope_theta = config['rope_theta']
#         self.hidden_size = config['hidden_size']          # 2304
#         self.num_heads = config['num_attention_heads']    # 8
#         self.num_kv_heads = config['num_key_value_heads'] # 4
#         self.head_dim = config['head_dim']                # 256
#         self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
#         self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)
# 
#     def _rotate(self, x: torch.Tensor):
#         seq_len = x.size(dim=2)
#         half_dim = self.head_dim // 2  # 128
#         freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
# 
#         positions = torch.arange(seq_len, dtype=torch.float32)
# 
#         # angles: (seq_len, half_dim) — each row is a position, each column is a pair
#         angles = torch.outer(positions, freqs)
# 
#         # cos and sin: same shape
#         cos = angles.cos().unsqueeze(0).unsqueeze(0)
#         sin = angles.sin().unsqueeze(0).unsqueeze(0)
# 
#         x_even = x[..., 0::2]  # (batch, num_heads, seq_len, 128)
#         x_odd  = x[..., 1::2]  # same shape
# 
#         # Apply rotation
#         x_rot_even = x_even * cos - x_odd * sin
#         x_rot_odd  = x_even * sin + x_odd * cos
# 
#         # Interleave back together
#         return torch.stack([x_rot_even, x_rot_odd], dim=-1).flatten(-2)
# 
#     def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
#         batch_size = x.size(dim=0)
#         seq_len = x.size(dim=1)
#         q_rot = self._rotate(self.q_proj(x)
#             .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
#             )
#         k_rot = self._rotate(self.k_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
#         v = (self.v_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
# 
#         k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
#         v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
# 
#         scores = q_rot @ k_expanded.transpose(-2, -1) / self.head_dim ** 0.5 # -2, -1 transposes only those dimensions
#         scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
# ```



# Looks correct! The softcapping formula is right — scores are smoothly clamped to ±50 before softmax.
# 
# Next step: apply **softmax** along the last dimension (so each query token's attention weights sum to 1), then multiply by the values. Want to try those two lines?


# ```python
# import torch
# import torch.nn as nn
# 
# class GemmaAttention(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.attn_logit_softcapping = config['attn_logit_softcapping']
#         self.rope_theta = config['rope_theta']
#         self.hidden_size = config['hidden_size']          # 2304
#         self.num_heads = config['num_attention_heads']    # 8
#         self.num_kv_heads = config['num_key_value_heads'] # 4
#         self.head_dim = config['head_dim']                # 256
#         self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
#         self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)
# 
#     def _rotate(self, x: torch.Tensor):
#         seq_len = x.size(dim=2)
#         half_dim = self.head_dim // 2  # 128
#         freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
# 
#         positions = torch.arange(seq_len, dtype=torch.float32)
# 
#         # angles: (seq_len, half_dim) — each row is a position, each column is a pair
#         angles = torch.outer(positions, freqs)
# 
#         # cos and sin: same shape
#         cos = angles.cos().unsqueeze(0).unsqueeze(0)
#         sin = angles.sin().unsqueeze(0).unsqueeze(0)
# 
#         x_even = x[..., 0::2]  # (batch, num_heads, seq_len, 128)
#         x_odd  = x[..., 1::2]  # same shape
# 
#         # Apply rotation
#         x_rot_even = x_even * cos - x_odd * sin
#         x_rot_odd  = x_even * sin + x_odd * cos
# 
#         # Interleave back together
#         return torch.stack([x_rot_even, x_rot_odd], dim=-1).flatten(-2)
# 
#     def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
#         batch_size = x.size(dim=0) # Number of prompts processed in parallel
#         seq_len = x.size(dim=1)
#         q_rot = self._rotate(self.q_proj(x)
#             .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
#             )
#         k_rot = self._rotate(self.k_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
#         v = (self.v_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
# 
#         k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
#         v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
# 
#         scores = q_rot @ k_expanded.transpose(-2, -1) / self.head_dim ** 0.5 # -2, -1 transposes only those dimensions
#         scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
#         soft_max_values = torch.softmax(scores, dim=-1) @ v_expanded # dim (batch_size, num_heads, seq_len, head_dim) torch.softmax needs a dim argument — the last dimension (so each row of attention weights sums to 1) One bug: dim=1 softmaxes across heads — you want dim=-1 to softmax across the key positions (so each query token's attention weights sum to 1).
#         output = soft_max_values.transpose(-2, -1).flatten(-2, -1) # Transpose swaps num_heads <-> seq_len, then flatten to (batch, seq_len, num_heads * head_dim)
# ```



# Almost! One bug in the last line — the transpose is swapping the wrong dimensions. Right now:
# 
# - `soft_max_values`: `(batch, 8, seq_len, 256)` — heads is dim 1, seq_len is dim 2
# 
# You want to swap heads and seq_len to get `(batch, seq_len, 8, 256)` before flattening. So use `.transpose(1, 2)` instead of `.transpose(-2, -1)`.
# 
# Also, don't forget the final `o_proj` call! After flattening you should have shape `(batch, seq_len, 2048)`, and `o_proj` maps that back to `(batch, seq_len, 2304)`.


# What torch method can be used to flatten a tensor?



# You can use `.flatten(start_dim, end_dim)` — for your case:
# 
# ```python
# output.flatten(-2, -1)
# ```
# 
# But remember you need to transpose back first so `num_heads` and `seq_len` are in the right order! Right now `output` is `(batch, num_heads, seq_len, head_dim)`, but you need `(batch, seq_len, num_heads * head_dim)` before passing to `o_proj`.


# How is -2, -1 different from 1,2 in a 4 dim tensor?



# They're the **same** for a 4D tensor! Negative indices count from the end:
# 
# - Dim 0 = dim -4
# - Dim 1 = dim -3
# - Dim 2 = dim -2
# - Dim 3 = dim -1
# 
# So `-2, -1` and `2, 3` refer to the same dimensions. The difference in your case is that you need `.transpose(1, 2)` (or equivalently `.transpose(-3, -2)`) to swap `num_heads` and `seq_len` — not `(-2, -1)` which swaps `seq_len` and `head_dim`.
# 
# Does that clarify it?


# ```python
# import torch
# import torch.nn as nn
# 
# class GemmaAttention(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.attn_logit_softcapping = config['attn_logit_softcapping']
#         self.rope_theta = config['rope_theta']
#         self.hidden_size = config['hidden_size']          # 2304
#         self.num_heads = config['num_attention_heads']    # 8
#         self.num_kv_heads = config['num_key_value_heads'] # 4
#         self.head_dim = config['head_dim']                # 256
#         self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
#         self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
#         self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)
# 
#     def _rotate(self, x: torch.Tensor):
#         seq_len = x.size(dim=2)
#         half_dim = self.head_dim // 2  # 128
#         freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
# 
#         positions = torch.arange(seq_len, dtype=torch.float32)
# 
#         # angles: (seq_len, half_dim) — each row is a position, each column is a pair
#         angles = torch.outer(positions, freqs)
# 
#         # cos and sin: same shape
#         cos = angles.cos().unsqueeze(0).unsqueeze(0)
#         sin = angles.sin().unsqueeze(0).unsqueeze(0)
# 
#         x_even = x[..., 0::2]  # (batch, num_heads, seq_len, 128)
#         x_odd  = x[..., 1::2]  # same shape
# 
#         # Apply rotation
#         x_rot_even = x_even * cos - x_odd * sin
#         x_rot_odd  = x_even * sin + x_odd * cos
# 
#         # Interleave back together
#         return torch.stack([x_rot_even, x_rot_odd], dim=-1).flatten(-2)
# 
#     def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
#         batch_size = x.size(dim=0) # Number of prompts processed in parallel
#         seq_len = x.size(dim=1)
#         q_rot = self._rotate(self.q_proj(x)
#             .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
#             )
#         k_rot = self._rotate(self.k_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
#         v = (self.v_proj(x)
#             .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
#             .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
#         )
# 
#         k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
#         v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
# 
#         scores = q_rot @ k_expanded.transpose(-2, -1) / self.head_dim ** 0.5 # -2, -1 transposes only those dimensions
#         scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
#         soft_max_values = torch.softmax(scores, dim=-1) @ v_expanded # dim (batch_size, num_heads, seq_len, head_dim) torch.softmax needs a dim argument — the last dimension (so each row of attention weights sums to 1) One bug: dim=1 softmaxes across heads — you want dim=-1 to softmax across the key positions (so each query token's attention weights sum to 1).
#         output = self.o_proj(soft_max_values.transpose(1, 2).flatten(2, 3)) # Transpose swaps num_heads <-> seq_len, then flatten (batch_size, seq_len, num_heads, head_dim) to (batch, seq_len, num_heads * head_dim)
# ```



# That's correct! The transpose and flatten now produce `(batch, seq_len, 2048)`, and `o_proj` maps it to `(batch, seq_len, 2304)` — matching the input shape.
# 
# The attention module is complete! Ready to test it, or move on to the next component (MLP)?


import torch
import torch.nn as nn

class GemmaAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_logit_softcapping = config['attn_logit_softcapping']
        self.rope_theta = config['rope_theta']
        self.hidden_size = config['hidden_size']          # 2304
        self.num_heads = config['num_attention_heads']    # 8
        self.num_kv_heads = config['num_key_value_heads'] # 4
        self.head_dim = config['head_dim']                # 256
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads*self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads*self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads*self.head_dim, self.hidden_size, bias=False)

    def _rotate(self, x: torch.Tensor):
        # Gemma uses the "half-split" RoPE convention: pair dim i with dim (i + head_dim/2),
        # not adjacent dims. cos/sin are computed once for half_dim, then duplicated so the
        # per-dim broadcast matches the concat([-x2, x1], ...) rotate_half operation.
        seq_len = x.size(dim=2)
        half_dim = self.head_dim // 2

        freqs = 1.0 / (self.rope_theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(positions, freqs)  # (seq_len, half_dim)

        emb = torch.cat([angles, angles], dim=-1)  # (seq_len, head_dim)
        cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
        sin = emb.sin().unsqueeze(0).unsqueeze(0)

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]
        rotated = torch.cat([-x2, x1], dim=-1)  # rotate_half
        return x * cos + rotated * sin

    def forward(self, x: torch.Tensor): # x => batch, seq_len, hidden_size
        batch_size = x.size(dim=0) # Number of prompts processed in parallel
        seq_len = x.size(dim=1)
        q_rot = self._rotate(self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_heads, head_dim] => [batch, num_heads, seq_len, head_dim]
            )
        k_rot = self._rotate(self.k_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )
        v = (self.v_proj(x)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim) # Split query dimensions to create independent query heads
            .transpose(1, 2) # Swap dimensions to go from shape [batch_size, seq_len, num_kv_heads, head_dim] => [batch, num_kv_heads, seq_len, head_dim]
        )

        k_expanded = k_rot.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension
        v_expanded = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1) # dimension 1 is the kv_heads dimension

        scores = q_rot @ k_expanded.transpose(-2, -1) / self.head_dim ** 0.5 # -2, -1 transposes only those dimensions
        scores = self.attn_logit_softcapping * torch.tanh(scores / self.attn_logit_softcapping)
        # Causal mask: each token may only attend to itself and prior tokens.
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype), diagonal=1)
        scores = scores + causal_mask
        soft_max_values = torch.softmax(scores, dim=-1) @ v_expanded # dim (batch_size, num_heads, seq_len, head_dim) torch.softmax needs a dim argument — the last dimension (so each row of attention weights sums to 1) One bug: dim=1 softmaxes across heads — you want dim=-1 to softmax across the key positions (so each query token's attention weights sum to 1).
        return self.o_proj(soft_max_values.transpose(1, 2).flatten(2, 3)) # Transpose swaps num_heads <-> seq_len, then flatten (batch_size, seq_len, num_heads, head_dim) to (batch, seq_len, num_heads * head_dim)



# ### Test it


# How would we test it?



# A simple smoke test: create an instance with your `config`, pass in a dummy tensor, and check the output shape matches the input shape.
# 
# ```python
# attn = GemmaAttention(config)
# x = torch.randn(1, 10, 2304)  # batch=1, seq_len=10, hidden_size=2304
# output = attn(x)
# output.shape
# ```
# 
# You should get `torch.Size([1, 10, 2304])`. Try it!



log.info("Smoke test: GemmaAttention forward pass on (1, 10, 2304)")
attn = GemmaAttention(config)
x = torch.randn(1, 10, 2304)  # batch=1, seq_len=10, hidden_size=2304
output = attn(x)
log.info("GemmaAttention output shape: %s", tuple(output.shape))
output.shape

#> torch.Size([1, 10, 2304])


# ## Multi-layer perceptron (MLP)


# How do we add the MLP part?



# The MLP in Gemma 2 uses a **gated** design with three linear layers:
# 
# 1. `gate_proj`: 2304 → 9216 (with an activation function applied)
# 2. `up_proj`: 2304 → 9216 (no activation)
# 3. `down_proj`: 9216 → 2304
# 
# The output is: `down_proj(activation(gate_proj(x)) * up_proj(x))`
# 
# The gate and up projections are multiplied together — the gate controls *which* features matter, and up provides the content. Then `down_proj` maps back to hidden_size.
# 
# The activation function is `gelu_pytorch_tanh` (from the config). In PyTorch this is `nn.functional.gelu(x, approximate='tanh')`.
# 
# Want to try writing the class yourself?


import torch.nn as nn

class Gemma2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']
        self.intermediate_size = config['intermediate_size']
        # gate_proj: 2304 → 9216 (with an activation function applied)
        # up_proj: 2304 → 9216 (no activation)
        # down_proj: 9216 → 2304
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.gelu(self.gate_proj(x), approximate='tanh')*self.up_proj(x))


# How is the implementation?



# That's correct! The three projections have the right dimensions and the gated formula is right. You can test it the same way:
# 
# ```python
# mlp = Gemma2MLP(config)
# x = torch.randn(1, 10, 2304)
# output = mlp(x)
# output.shape
# ```
# 
# Should give `torch.Size([1, 10, 2304])`.


log.info("Smoke test: Gemma2MLP forward pass on (1, 10, 2304)")
mlp = Gemma2MLP(config)
x = torch.randn(1, 10, 2304)
output = mlp(x)
log.info("Gemma2MLP output shape: %s", tuple(output.shape))
output.shape

#> torch.Size([1, 10, 2304])


# ### RMSNorm


# What's next?



# Next component is **RMSNorm** — Gemma's normalization layer. It's simpler than LayerNorm: it scales by the root-mean-square of the vector, without subtracting the mean. Gemma 2 uses it before both attention and MLP (pre-norm), and also a final one before the output.
# 
# It has one learnable parameter — a scaling weight vector of size `hidden_size`. The computation is:
# 
# ```
# output = x / sqrt(mean(x²) + eps) * weight
# ```
# 
# Want to try writing it yourself?


# WHat is weight in the config?



# The `weight` isn't in the config — it's a **learned parameter** that gets loaded from the trained model weights later (same as the projection matrices in attention and MLP).
# 
# What *is* in the config is `rms_norm_eps` (1e-6), which is the small epsilon added for numerical stability. So in `__init__` you'd store `config['rms_norm_eps']` and create `self.weight = nn.Parameter(torch.ones(hidden_size))` — initialized to ones and then overwritten when we load the real weights.
# 
# Want to try writing the class?


import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rms_eps = config['rms_norm_eps']
        self.hidden_size = config['hidden_size']

        # Gemma trains weight as an offset from 1, so init at 0 (identity = 1 + 0).
        self.weight = nn.Parameter(torch.zeros(self.hidden_size))

    def forward(self, x):
        normed = x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.rms_eps)
        return normed * (1.0 + self.weight)


# How's this?



# The implementation is correct! The `dim=-1` and `keepdim=True` are right.
# 
# One clarification on your comment though — the `sqrt(hidden_size)` scaling in Gemma is applied to the **embedding layer**, not to RMSNorm. So you can remove that comment from here — we'll handle it when we build the embedding layer.
# 
# Ready to assemble the transformer block? It combines `RMSNorm → Attention → RMSNorm → MLP` with residual connections.


# ## Transformer block


# Yes



# The transformer block follows a **pre-norm** design with residual connections:
# 
# ```
# x → RMSNorm → Attention → + x  (residual)
#   → RMSNorm → MLP → + result  (residual)
# ```
# 
# The residual connections (adding the input back) help gradients flow during training and let each layer learn small adjustments rather than full transformations.
# 
# Gemma 2 also adds **post-attention and post-MLP normalization** — so it's actually:
# 
# ```
# x → RMSNorm(pre) → Attention → + x → RMSNorm(post) → + x
#   → RMSNorm(pre) → MLP → + x → RMSNorm(post) → + x
# ```
# 
# Want to try building this class? You'll need four RMSNorm layers and one each of attention and MLP.


class GemmaTransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pre_attention_rms_norm = RMSNorm(config)
        self.post_attention_rms_norm = RMSNorm(config)
        self.pre_mlp_rms_norm = RMSNorm(config)
        self.post_mlp_rms_norm = RMSNorm(config)
        self.attention = GemmaAttention(config)
        self.mlp = Gemma2MLP(config)

    def forward(self, x):
        residual = x

        # Attention
        x_norm = self.pre_attention_rms_norm(x) # pre-norm
        attention = self.attention(x_norm)
        attention_output = self.post_attention_rms_norm(attention) + residual

        # MLP
        residual = attention_output
        pre_mlp_norm = self.pre_mlp_rms_norm(attention_output) # pre-MLP norm
        mlp = self.mlp(pre_mlp_norm)
        return self.post_mlp_rms_norm(mlp) + residual



# What does this implementaion look like?



# The implementation looks correct! The pre-norm, post-norm, and residual connections all flow properly:
# 
# ```
# x → pre_attn_norm → attention → post_attn_norm → + x
#   → pre_mlp_norm → MLP → post_mlp_norm → + result
# ```
# 
# One small thing — `self.transformer_blocks = config['num_hidden_layers']` isn't needed here since this class represents just **one** block (you'll stack 26 of them later in the full model). It's harmless but you could remove it to avoid confusion.
# 
# Want to test it?


# Yes, let's test it



# ```python
# block = GemmaTransformerBlock(config)
# x = torch.randn(1, 10, 2304)
# output = block(x)
# output.shape
# ```
# 
# Should give `torch.Size([1, 10, 2304])`. Try it!


log.info("Smoke test: GemmaTransformerBlock forward pass on (1, 10, 2304)")
block = GemmaTransformerBlock(config)
x = torch.randn(1, 10, 2304)
output = block(x)
log.info("GemmaTransformerBlock output shape: %s", tuple(output.shape))
output.shape


#> torch.Size([1, 10, 2304])


# ### Gemma Model


# What's next?



# Now for the **full model**! We need to assemble:
# 
# 1. **Token embedding** — maps token IDs to vectors (`vocab_size → hidden_size`)
# 2. **26 transformer blocks** stacked
# 3. **Final RMSNorm**
# 4. **LM head** — projects back to vocabulary (`hidden_size → vocab_size`) to get logits
# 
# Gemma also scales the embeddings by `sqrt(hidden_size)` after lookup, and applies `final_logit_softcapping` (30.0) to the output logits.
# 
# Want to try writing the full model class?


# How to stack the transformer blocks?



# Use `nn.ModuleList` to create a list of 26 blocks:
# 
# ```python
# self.layers = nn.ModuleList([
#     GemmaTransformerBlock(config) for _ in range(config['num_hidden_layers'])
# ])
# ```
# 
# Then in `forward`, loop through them:
# 
# ```python
# for layer in self.layers:
#     x = layer(x)
# ```
# 
# `nn.ModuleList` ensures all the parameters inside are registered properly (unlike a plain Python list).


# ```python
# class GemmaModel(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.transformer_blocks = config['num_hidden_layers']
#         self.vocab_size = config['vocab_size']
#         self.hidden_size = config['hidden_size']
#         self.final_logit_softcapping = config['final_logit_softcapping']
# 
#         self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)# token embedding
#         self.layers = nn.ModuleList([GemmaTransformerBlock(config) for _ in range(self.transformer_blocks)]) # transformer blocks
#         self.final_rms_norm = RMSNorm(config) # final normalization layer
#         self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False) # Project back from hidden layer -> vocab
# 
#     def forward(self, x):
#         x = self.embedding(x) * torch.sqrt(self.hidden_size) 
# 
#         for layer in self.layers:
#             x = layer(x)
# 
#         x = self.final_rms_norm(x)
#         logits = self.lm_head(x)
#         return self.final_logit_softcapping * torch.tanh(logits / self.final_logit_softcapping)
#         
#         
# 
# ```



# That looks correct! The embedding scaling, transformer stack, final norm, LM head, and logit softcapping are all in the right order.
# 
# One thing to know for later: Gemma 2 **ties** the embedding and LM head weights — they share the same matrix. So when we load the real weights, we'll set `self.lm_head.weight = self.embedding.weight` instead of having two separate matrices. For now, testing with random weights works fine.
# 
# Want to test it? You'll need to pass **token IDs** (integers) instead of floats this time:
# 
# ```python
# model = GemmaModel(config)
# token_ids = torch.randint(0, 256000, (1, 10))
# output = model(token_ids)
# output.shape
# ```
# 
# Should give `torch.Size([1, 10, 256000])`.


# If I want to use the same weights, could I transpose the embedding layer?



# Great question! In Gemma, the embedding and LM head weights are actually **tied** (shared). And conveniently, no transpose is needed — both have the same shape:
# 
# - `nn.Embedding.weight`: `(vocab_size, hidden_size)` = `(256000, 2304)`
# - `nn.Linear.weight`: `(out_features, in_features)` = `(256000, 2304)`
# 
# So you can simply share them in `__init__`:
# 
# ```python
# self.lm_head.weight = self.embedding.weight
# ```
# 
# This saves ~590M parameters and is what Gemma actually does. Want to add that to your model?


# Their dimensions are differents, right? lm_head is (2304, 256000), and embedding is (256000, 2304)



# Actually no — `nn.Linear` stores its weight as `(out_features, in_features)`, not `(in_features, out_features)`. So:
# 
# - `nn.Embedding(256000, 2304).weight` → `(256000, 2304)`
# - `nn.Linear(2304, 256000).weight` → `(256000, 2304)`
# 
# They're the same shape! PyTorch's `nn.Linear` internally does `x @ weight.T`, which is why the weight is stored transposed compared to what you might expect.
# 
# You can verify by running:
# 
# ```python
# print(model.embedding.weight.shape)
# print(model.lm_head.weight.shape)
# ```


# Does it make sense to add self.lm_head.weight = self.embedding.weight to the model init?



# Yes! That's exactly what Gemma does. It reduces parameters and often improves training stability. Add it right after both layers are defined:
# 
# ```python
# self.lm_head.weight = self.embedding.weight
# ```


# class GemmaModel(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.transformer_blocks = config['num_hidden_layers']
#         self.vocab_size = config['vocab_size']
#         self.hidden_size = config['hidden_size']
#         self.final_logit_softcapping = config['final_logit_softcapping']
# 
#         self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)# token embedding
#         self.layers = nn.ModuleList([GemmaTransformerBlock(config) for _ in range(self.transformer_blocks)]) # transformer blocks
#         self.final_rms_norm = RMSNorm(config) # final normalization layer
#         self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False) # Project back from hidden layer -> vocab
# 
#         self.lm_head.weight = self.embedding.weight
#         
#     def forward(self, x):
#         x = self.embedding(x) * torch.sqrt(self.hidden_size) 
# 
#         for layer in self.layers:
#             x = layer(x)
# 
#         x = self.final_rms_norm(x)
#         logits = self.lm_head(x)
#         return self.final_logit_softcapping * torch.tanh(logits / self.final_logit_softcapping)



# Looks great! The weight tying is in place. Try testing it now:
# 
# ```python
# model = GemmaModel(config)
# token_ids = torch.randint(0, 256000, (1, 10))
# output = model(token_ids)
# output.shape
# ```
# 
# Should give `torch.Size([1, 10, 256000])`.


import torch.nn as nn

class GemmaModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transformer_blocks = config['num_hidden_layers']
        self.vocab_size = config['vocab_size']
        self.hidden_size = config['hidden_size']
        self.final_logit_softcapping = config['final_logit_softcapping']

        log.info(
            "GemmaModel.__init__: assembling embedding(%d→%d), %d transformer blocks, final RMSNorm, lm_head(%d→%d)",
            self.vocab_size, self.hidden_size,
            self.transformer_blocks,
            self.hidden_size, self.vocab_size,
        )
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)# token embedding
        self.layers = nn.ModuleList([GemmaTransformerBlock(config) for _ in range(self.transformer_blocks)]) # transformer blocks
        self.final_rms_norm = RMSNorm(config) # final normalization layer
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False) # Project back from hidden layer -> vocab
        # Gemma ties the LM head to the embedding matrix — the checkpoint has no lm_head.weight.
        self.lm_head.weight = self.embedding.weight

    def forward(self, x):
        log.info("GemmaModel.forward: input token_ids shape=%s", tuple(x.shape))
        x = self.embedding(x) * (self.hidden_size ** 0.5)
        log.debug("after embedding + scale: shape=%s", tuple(x.shape))

        for i, layer in enumerate(self.layers):
            x = layer(x)
            log.debug("after transformer block %d/%d: shape=%s", i + 1, self.transformer_blocks, tuple(x.shape))

        x = self.final_rms_norm(x)
        log.debug("after final RMSNorm: shape=%s", tuple(x.shape))
        logits = self.lm_head(x)
        log.debug("after lm_head (pre-softcap): shape=%s", tuple(logits.shape))
        capped = self.final_logit_softcapping * torch.tanh(logits / self.final_logit_softcapping)
        log.info("GemmaModel.forward: output logits shape=%s (softcapped at ±%s)", tuple(capped.shape), self.final_logit_softcapping)
        return capped



log.info("Building full GemmaModel (%d transformer blocks)...", config["num_hidden_layers"])
model = GemmaModel(config)
n_params = sum(p.numel() for p in model.parameters())
log.info("GemmaModel built: %.2fM parameters", n_params / 1e6)
log.info("Running forward pass on random token ids of shape (1, 10)...")
token_ids = torch.randint(0, 256000, (1, 10))
output = model(token_ids)
log.info("GemmaModel output shape: %s", tuple(output.shape))


# load model
from huggingface_hub import snapshot_download

log.info("Downloading full snapshot for google/gemma-2-2b (this may take a while on first run)...")
model_path = snapshot_download("google/gemma-2-2b")
log.info("Snapshot ready at: %s", model_path)


# load tensors
from safetensors.torch import load_file
import glob

weight_files = sorted(glob.glob(f"{model_path}/*.safetensors"))
log.info("Found %d safetensors weight file(s):", len(weight_files))
for f in weight_files:
    log.info("  - %s", f)

# Merge weight files

state_dict = {}
for f in weight_files:
    log.info("Loading weights from %s", f)
    state_dict.update(load_file(f))
log.info("Merged state_dict contains %d tensors", len(state_dict))


# Maps names in state_dict to my class implementation
log.info("Remapping HF weight names to local class names...")
new_state_dict = {}
for k, v in state_dict.items():
    original = k
    k = k.replace("model.embed_tokens", "embedding")
    k = k.replace("model.norm", "final_rms_norm")
    # Strip the remaining "model." prefix on per-layer keys like model.layers.N.*
    if k.startswith("model."):
        k = k[len("model."):]
    k = k.replace("self_attn", "attention")
    k = k.replace("input_layernorm", "pre_attention_rms_norm")
    k = k.replace("post_attention_layernorm", "post_attention_rms_norm")
    k = k.replace("pre_feedforward_layernorm", "pre_mlp_rms_norm")
    k = k.replace("post_feedforward_layernorm", "post_mlp_rms_norm")
    if k != original:
        log.debug("  %s -> %s", original, k)
    new_state_dict[k] = v

log.info("Loading remapped state_dict into GemmaModel (strict=False)...")
missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
log.info("load_state_dict: %d missing key(s), %d unexpected key(s)", len(missing), len(unexpected))
for k in missing:
    log.debug("  missing:    %s", k)
for k in unexpected:
    log.debug("  unexpected: %s", k)

log.info("Loading tokenizer from %s", model_path)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)
log.info("Tokenizer ready: vocab_size=%d", tokenizer.vocab_size)


# ## Generate text from a prompt

# Now that the model is built and weights are loaded, we can feed it a text
# prompt, tokenize it, run a forward pass, and decode the highest-probability
# next token repeatedly to produce a continuation.


def generate(prompt: str, max_new_tokens: int = 32) -> str:
    log.info("generate: prompt=%r, max_new_tokens=%d", prompt, max_new_tokens)
    # model.eval()

    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    log.info("generate: tokenized prompt -> %d tokens, shape=%s", input_ids.size(1), tuple(input_ids.shape))

    generated = input_ids
    with torch.no_grad():
        for step in range(max_new_tokens):
            logits = model(generated)
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            log.info(
                "generate: step %d/%d, next_token_id=%d, decoded=%r",
                step + 1, max_new_tokens,
                int(next_token.item()),
                tokenizer.decode(next_token[0]),
            )
            if tokenizer.eos_token_id is not None and int(next_token.item()) == tokenizer.eos_token_id:
                log.info("generate: hit EOS at step %d, stopping", step + 1)
                break

    return tokenizer.decode(generated[0], skip_special_tokens=True)


import argparse

parser = argparse.ArgumentParser(description="Generate text from a prompt using the Gemma model.")
parser.add_argument("prompt", nargs="+", help="Prompt text to generate a continuation for.")
parser.add_argument("--max-new-tokens", type=int, default=16, help="Number of tokens to generate.")
args = parser.parse_args()

prompt = " ".join(args.prompt)
log.info("Running text generation on prompt: %r", prompt)
completion = generate(prompt, max_new_tokens=args.max_new_tokens)
log.info("Completion: %s", completion)
