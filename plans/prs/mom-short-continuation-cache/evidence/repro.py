"""Minimal MoM short-continuation cache reproduction for issue #1611."""
import torch
import torch.nn as nn

from fla.layers.mom import MomAttention
from fla.models.cache_utils import Cache
from fla.utils import device


class FixedRouter(nn.Module):
    def forward(self, hidden_states):
        route_one = hidden_states[..., :1] > 0
        logits = torch.where(
            route_one,
            torch.tensor(8., device=hidden_states.device),
            torch.tensor(-8., device=hidden_states.device),
        )
        return torch.cat((logits, -logits), dim=-1)


def make_layer():
    torch.manual_seed(123)
    layer = MomAttention(
        hidden_size=64,
        head_dim=32,
        num_heads=2,
        expand_v=1,
        num_memories=2,
        topk=1,
        conv_size=4,
        layer_idx=0,
    ).to(device=device, dtype=torch.float32).eval()
    layer.gate = FixedRouter().to(device=device)
    return layer


def make_inputs(route):
    torch.manual_seed(42)
    x = torch.randn(1, len(route), 64, device=device, dtype=torch.float32)
    x[..., 0] = torch.tensor(route, device=device, dtype=torch.float32)
    return x


def run_case(name, route):
    inputs = make_inputs(route)
    prefill, continuation, decode = inputs[:, :4], inputs[:, 4:9], inputs[:, 9:]
    with torch.no_grad():
        layer = make_layer()
        expected = layer(inputs)[0]
        layer = make_layer()
        cache = Cache()
        actual_prefill = layer(prefill, past_key_values=cache, use_cache=True)[0]
        actual_continuation = layer(continuation, past_key_values=cache, use_cache=True)[0]
        actual_decode = layer(decode, past_key_values=cache, use_cache=True)[0]
    prefix_error = (expected[:, :4] - actual_prefill).abs().max().item()
    continuation_error = (expected[:, 4:9] - actual_continuation).abs()
    decode_error = (expected[:, 9:] - actual_decode).abs()
    counts = [route.count(-1), route.count(1)]
    continuation_counts = [route[4:9].count(-1), route[4:9].count(1)]
    print(name, "total_counts", counts, "continuation_counts", continuation_counts,
          "prefix_max_abs", prefix_error, "continuation_max_abs", continuation_error.max().item(),
          "continuation_mean_abs", continuation_error.mean().item(),
          "decode_max_abs", decode_error.max().item(),
          "decode_mean_abs", decode_error.mean().item(), flush=True)
    assert torch.isfinite(actual_continuation).all()
    assert torch.isfinite(actual_decode).all()


print(torch.__version__, device, torch.cuda.get_device_name(), flush=True)
run_case("short_memory0", [-1, 1, -1, 1, -1, -1, -1, 1, 1, -1])
run_case("short_memory1", [-1, 1, -1, 1, 1, 1, -1, -1, -1, 1])
