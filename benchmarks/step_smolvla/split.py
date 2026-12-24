"""SmolVLA with its default recipe (vision and language model frozen) without the work that the frozen part does not need.  Same mathematics.

The tokens of pictures and text do not attend to the state token nor to the actions, and no weight that touches them is trained. So they
run once without gradients; only the state token (its projection is trained) and the action expert run with gradients."""

import types
import torch
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope


def _rest(layer, att, h):
    """what follows the attention in a layer; like the original, sums keep the type of the layer (bfloat16), whatever comes in"""
    o = layer.self_attn.o_proj(att.to(layer.self_attn.o_proj.weight.dtype))
    o = (o + h).to(o.dtype)
    u = layer.mlp(layer.post_attention_layernorm(o))
    return (u + o).to(u.dtype)


def _qkv(layer, h):
    h = layer.input_layernorm(h)
    s = (*h.shape[:-1], -1, layer.self_attn.head_dim)
    h = h.to(layer.self_attn.q_proj.weight.dtype)
    a = layer.self_attn
    return a.q_proj(h).view(s), a.k_proj(h).view(s), a.v_proj(h).view(s)


@torch.no_grad()
def frozen_prefix(self, h, mask, pos):
    """keys and values of the frozen tokens in every layer"""
    vlm, exp = self.get_model_layers([self.get_vlm_model().text_model, self.lm_expert])
    out = []
    hd = self.vlm.config.text_config.head_dim
    n = len(vlm)
    for i, layer in enumerate(vlm):
        q, k, v = _qkv(layer, h)
        if _joint(self, i):
            t = exp[i].self_attn.q_proj.weight.dtype if exp[i] is not None else q.dtype
            t = torch.promote_types(q.dtype, t)
            q, k, v = q.to(t), k.to(t), v.to(t)
        k = apply_rope(k, pos)
        out.append((k, v))
        if i + 1 < n:
            h = _rest(layer, self.eager_attention_forward(mask, h.shape[0], hd, apply_rope(q, pos), k, v), h)
    return out


def _joint(self, i):
    return "cross" not in self.attention_mode or (
        self.self_attn_every_n_layers > 0 and i % self.self_attn_every_n_layers == 0
    )


def split_forward(
    self, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None, use_cache=None
):
    P = getattr(self, "frozen_tokens", 0)
    self.frozen_tokens = 0
    if (
        not P
        or use_cache
        or past_key_values is not None
        or inputs_embeds[0] is None
        or inputs_embeds[1] is None
        or not self.train_expert_only
        or not torch.is_grad_enabled()
    ):
        return self.whole_forward(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
        )
    pre, x = inputs_embeds
    B, L = pre.shape[:2]
    s = pre[:, P:]
    S = L - P
    hd = self.vlm.config.text_config.head_dim
    att = self.eager_attention_forward
    kv = getattr(self, "given_kv", None)
    self.given_kv = None
    if kv is None:
        kv = frozen_prefix(self, pre[:, :P].detach(), attention_mask[:, :P, :P], position_ids[:, :P])
    vlm, exp = self.get_model_layers([self.get_vlm_model().text_model, self.lm_expert])
    n = len(vlm)
    ps, px = position_ids[:, P:L], position_ids[:, L:]
    for i, (a, b) in enumerate(zip(vlm, exp)):
        K, V = kv[i]
        q, k, v = _qkv(a, s)
        last = i + 1 == n
        if _joint(self, i):
            if b is not None:
                q2, k2, v2 = _qkv(b, x)
                q, k, v = torch.cat([q, q2], 1), torch.cat([k, k2], 1), torch.cat([v, v2], 1)
            e = L + (x.shape[1] if b is not None else 0)
            p = position_ids[:, P:e]
            q, k = apply_rope(q, p), apply_rope(k, p)
            o = att(attention_mask[:, P:e, :e], B, hd, q, torch.cat([K, k], 1), torch.cat([V, v], 1))
            so, xo = o[:, :S], o[:, S:]
        else:
            q, k = apply_rope(q, ps), apply_rope(k, ps)
            k, v = torch.cat([K, k], 1), torch.cat([V, v], 1)
            so = None if last else att(attention_mask[:, P:L, :L], B, hd, q, k, v)
            if b is not None:
                h = b.input_layernorm(x)
                w = b.self_attn
                h = h.to(w.q_proj.weight.dtype)
                q2 = w.q_proj(h).view(*h.shape[:-1], -1, w.head_dim)
                k2 = w.k_proj(k.to(w.k_proj.weight.dtype).reshape(B, L, -1)).view(B, L, -1, w.head_dim)
                v2 = w.v_proj(v.to(w.v_proj.weight.dtype).reshape(B, L, -1)).view(B, L, -1, w.head_dim)
                xo = att(attention_mask[:, L:, :L], B, hd, apply_rope(q2, px - px.min(1, keepdim=True).values), k2, v2)
        if not last:
            s = _rest(a, so, s)
        if b is not None:
            x = _rest(b, xo, x)
    return [None, self.lm_expert.norm(x)], None


def install(policy):
    """policy: a SmolVLAPolicy"""
    m = policy.model
    w = m.vlm_with_expert
    if not (w.train_expert_only and w.freeze_vision_encoder):
        raise ValueError("the vision and language model are not frozen")
    w.whole_forward = w.forward
    w.forward = types.MethodType(split_forward, w)
    embed = m.embed_prefix

    def embed_prefix(*a, **k):
        e, pad, att = embed(*a, **k)
        f = att[0].int()
        P = int(f.argmax()) if f.any() else 0  # the first token that starts a new attention block: the state
        w.frozen_tokens = P if P and not (~pad[:, P:]).any() else 0
        return e, pad, att

    m.embed_prefix = embed_prefix
    return policy
