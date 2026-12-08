"""Scalar exercises for grouped policy objectives."""

import math


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Tham số số không hợp lệ.")
    return value


def _positive_int(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("Tham số nguyên dương không hợp lệ.")
    return value


def _sample_std(values):
    count = len(values)
    if count <= 1:
        return 0.0
    mean = sum(values) / count
    variance = sum((item - mean) ** 2 for item in values) / (count - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or scale not in {"group", "batch", "none"}:
        raise ValueError("rewards hoặc scale không hợp lệ.")
    group_size = _positive_int(G)
    epsilon = _finite(eps)
    if epsilon < 0:
        raise ValueError("eps phải không âm.")
    if not rewards:
        return [], 0.0
    if len(rewards) % group_size:
        raise ValueError("Độ dài rewards phải chia hết cho G.")
    values = [_finite(reward) for reward in rewards]
    batch_std = _sample_std(values) if scale == "batch" else None
    advantages = []
    zero_groups = 0
    group_count = len(values) // group_size
    for start in range(0, len(values), group_size):
        group = values[start:start + group_size]
        mean = sum(group) / len(group)
        group_std = _sample_std(group)
        spread = batch_std if scale == "batch" else group_std
        if spread <= 1e-8:
            zero_groups += 1
        if scale == "none":
            denominator = 1.0
        else:
            denominator = spread + epsilon
        if denominator == 0:
            advantages.extend(0.0 for _ in group)
        else:
            advantages.extend((reward - mean) / denominator for reward in group)
    return advantages, zero_groups / group_count


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    weight = _finite(ratio)
    advantage = _finite(adv)
    low = _finite(eps_low)
    high = low if eps_high is None else _finite(eps_high)
    if weight < 0 or low < 0 or high < 0:
        raise ValueError("ratio và epsilon phải không âm.")
    clipped = min(max(weight, 1 - low), 1 + high)
    return -min(weight * advantage, clipped * advantage)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(per_token, list) or not isinstance(mask, list) or loss_type not in {"grpo", "dapo"}:
        raise ValueError("Batch hoặc loss_type không hợp lệ.")
    if len(per_token) != len(mask):
        raise ValueError("Loss và mask lệch số completion.")
    if not per_token:
        return 0.0
    kept_rows = []
    for losses, flags in zip(per_token, mask, strict=True):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi completion phải khớp loss và mask.")
        kept = []
        for loss, flag in zip(losses, flags, strict=True):
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("mask phải là int 0 hoặc 1.")
            if flag:
                kept.append(_finite(loss))
        kept_rows.append(kept)
    if loss_type == "grpo":
        means = [sum(row) / len(row) if row else 0.0 for row in kept_rows]
        return sum(means) / len(means)
    kept_tokens = [loss for row in kept_rows for loss in row]
    if not kept_tokens:
        return 0.0
    return sum(kept_tokens) / len(kept_tokens)
