"""Write a quantized Qwen3 model for run/qwen.cu.

File: "LBQ1", 10 int32 (vocab, hidden, ffn, layers, heads, kv_heads, head_dim,
bits, head_bits, 0), 2 float32 (rope theta, norm eps), then the tensors in the
order below. A packed matrix is its lo, hi and sm arrays; norms are fp32.
"""
import struct

LAYER = ["input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_norm",
         "self_attn.k_norm", "self_attn.o_proj", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def write_model(path, model, packed, bits, head_bits):
    c = model.config
    theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
    norms = {n: p for n, p in model.named_parameters() if "norm" in n}
    with open(path, "wb") as f:
        def put(name):
            if name in packed:
                for t in packed[name]:
                    f.write(t.numpy().tobytes())
            else:
                f.write(norms[name + ".weight"].detach().float().cpu().numpy().tobytes())

        f.write(b"LBQ1" + struct.pack("<10i2f", c.vocab_size, c.hidden_size, c.intermediate_size, c.num_hidden_layers,
                                      c.num_attention_heads, c.num_key_value_heads, c.head_dim, bits, head_bits, 0,
                                      theta, c.rms_norm_eps))
        for i in range(c.num_hidden_layers):
            for n in LAYER:
                put(f"model.layers.{i}.{n}")
        put("model.norm")
        put("lm_head")
