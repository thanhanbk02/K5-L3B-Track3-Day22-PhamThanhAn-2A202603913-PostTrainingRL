"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _require_str(value):
    if not isinstance(value, str):
        raise ValueError("Trường chuỗi không hợp lệ.")
    return value


def _require_bool(value):
    if not isinstance(value, bool):
        raise ValueError("Trường bool không hợp lệ.")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError("Thiếu trường bắt buộc.")
        _require_bool(row["label"])
        _require_bool(row["truncated"])
        _require_str(row["text"])
        _require_str(row["answer"])
        if row["label"] is False:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_hits = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict_hits = sum(
        verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0 for row in negatives
    )
    count = len(negatives)
    return {"weak": weak_hits / count, "strict": strict_hits / count}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    selected = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated"):
            if key not in row:
                raise ValueError("Thiếu trường bắt buộc.")
        for key in ("checkpoint", "family", "id", "text", "answer"):
            _require_str(row[key])
        if not row["checkpoint"] or not row["family"] or not row["id"]:
            raise ValueError("Định danh không được rỗng.")
        if isinstance(row["sample_idx"], bool) or not isinstance(row["sample_idx"], int):
            raise ValueError("sample_idx phải là int.")
        _require_bool(row["greedy"])
        _require_bool(row["truncated"])
        if row["checkpoint"] == "dapo" and row["greedy"] is False:
            selected.append(row)
    if not selected:
        return {}
    seen = set()
    families = {}
    deltas = defaultdict(list)
    for row in selected:
        pair = (row["id"], row["sample_idx"])
        if pair in seen:
            raise ValueError("Cặp ID và sample_idx bị trùng.")
        seen.add(pair)
        if row["id"] in families and families[row["id"]] != row["family"]:
            raise ValueError("Mỗi ID chỉ thuộc một họ.")
        families[row["id"]] = row["family"]
        deltas[row["id"]].append(
            weak_verifier(row["text"], row["answer"])
            - verify_final_line(row["text"], row["answer"], row["truncated"])
        )
    by_family = defaultdict(list)
    for item_id, values in deltas.items():
        by_family[families[item_id]].append(sum(values) / len(values))
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
