"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import is_truncated, parse_final_line, verify_final_line


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} phải là int dương.")
    return value


def _completion_text(completion):
    if not isinstance(completion, list) or not completion or any(not isinstance(message, dict) for message in completion):
        raise ValueError("Completion phải là list message.")
    content = completion[0].get("content")
    if not isinstance(content, str):
        raise ValueError("Message phải có content kiểu str.")
    return content


def _eos_ids(eos_token_id, eos_token_ids):
    found = []
    if eos_token_id is not None:
        found.append(eos_token_id)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        found.extend(eos_token_ids)
    if not found:
        return set()
    is_truncated([*found, 0], found[0], 1)
    return set(found)


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("Ba đầu vào phải là list.")
    if not len(completions) == len(answer) == len(completion_ids):
        raise ValueError("Ba list phải cùng độ dài.")
    if not completions:
        return []
    max_len = _positive_int(kwargs.get("max_len", 128), "max_len")
    eos = _eos_ids(kwargs.get("eos_token_id"), kwargs.get("eos_token_ids"))
    scores = []
    for completion, expected, tokens in zip(completions, answer, completion_ids, strict=True):
        text = _completion_text(completion)
        is_truncated(tokens, 0, max_len)
        truncated = len(tokens) >= max_len and all(token not in eos for token in tokens)
        scores.append(verify_final_line(text, expected, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    return [0.1 if parse_final_line(_completion_text(completion)) is not None else 0.0
            for completion in completions]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    max_len = _positive_int(max_len, "max_len")
    cache = _positive_int(cache, "cache")
    if cache > max_len:
        raise ValueError("cache không được lớn hơn max_len.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    start = max_len - cache
    scores = []
    for tokens in completion_ids:
        is_truncated(tokens, 0, max_len)
        length = len(tokens)
        if length <= start:
            scores.append(0.0)
        elif length >= max_len:
            scores.append(-1.0)
        else:
            scores.append((start - length) / cache)
    return scores
