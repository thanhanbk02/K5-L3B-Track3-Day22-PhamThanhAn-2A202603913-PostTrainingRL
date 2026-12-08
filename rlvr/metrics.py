"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict
from collections.abc import Sequence


def _require_int(value, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Tham số nguyên không hợp lệ.")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError("Tham số nguyên ngoài miền.")
    return value


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Tham số số không hợp lệ.")
    return float(value)


def _nonempty_str(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Chuỗi định danh không hợp lệ.")
    return value


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    total = _require_int(n, 0)
    correct = _require_int(c, 0)
    draws = _require_int(k, 1)
    if draws > total or correct > total:
        raise ValueError("n, c, k ngoài miền.")
    wrong = total - correct
    if wrong < draws:
        return 1.0
    return 1.0 - math.comb(wrong, draws) / math.comb(total, draws)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("Cần ba dict cùng tập ID.")
    rounds = _require_int(iters, 1)
    _require_int(seed)
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    grouped = defaultdict(list)
    for item_id in sorted(a):
        _nonempty_str(item_id)
        grouped[_nonempty_str(families[item_id])].append(_finite(a[item_id]) - _finite(b[item_id]))
    ordered = [grouped[family] for family in sorted(grouped)]
    point = sum(delta for group in ordered for delta in group) / sum(map(len, ordered))
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        drawn = []
        for group in ordered:
            size = len(group)
            drawn.extend(group[rng.randrange(size)] for _ in range(size))
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return (point, means[math.ceil(0.025 * rounds) - 1], means[math.ceil(0.975 * rounds) - 1])


def _k_values(k_list):
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, Sequence):
        raise ValueError("k_list không hợp lệ.")
    values = [_require_int(k, 1) for k in k_list]
    if len(values) != len(set(values)):
        raise ValueError("k_list phải gồm các số dương khác nhau.")
    return values


def _validate_row(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("checkpoint", "family", "id"):
        if key not in row:
            raise ValueError("Thiếu khóa bắt buộc.")
        _nonempty_str(row[key])
    if "sample_idx" not in row or "length" not in row:
        raise ValueError("Thiếu khóa bắt buộc.")
    _require_int(row["sample_idx"], 0)
    _require_int(row["length"], 0)
    for key in ("greedy", "formatted", "truncated"):
        if not isinstance(row.get(key), bool):
            raise ValueError("Cờ bool không hợp lệ.")
    if isinstance(row.get("correct"), bool) or row.get("correct") not in (0, 1):
        raise ValueError("correct phải là 0 hoặc 1.")


def _metrics(rows, k_values):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    scores = {k: [] for k in k_values}
    for group in by_id.values():
        normal = [row for row in group if not row["greedy"]]
        correct = sum(row["correct"] for row in normal)
        for k in k_values:
            scores[k].append(pass_at_k(len(normal), correct, k))
    greedy = [row for row in rows if row["greedy"]]
    count = len(rows)
    result = {f"pass_at_{k}": sum(scores[k]) / len(scores[k]) for k in k_values}
    result["greedy_accuracy"] = sum(row["correct"] for row in greedy) / len(greedy)
    result["format_rate"] = sum(row["formatted"] for row in rows) / count
    result["truncation_rate"] = sum(row["truncated"] for row in rows) / count
    result["mean_length"] = sum(row["length"] for row in rows) / count
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    ks = _k_values(k_list)
    for row in rows:
        _validate_row(row)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["checkpoint"], row["id"])].append(row)
    for group in groups.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("Mỗi cặp checkpoint và id chỉ có một họ.")
        normal_count = sum(not row["greedy"] for row in group)
        if sum(row["greedy"] for row in group) != 1 or normal_count < 1:
            raise ValueError("Mỗi cặp cần đúng một mẫu greedy và ít nhất một mẫu thường.")
        indexes = [row["sample_idx"] for row in group]
        if len(indexes) != len(set(indexes)):
            raise ValueError("sample_idx bị trùng trong cặp.")
        if any(k > normal_count for k in ks):
            raise ValueError("k lớn hơn số mẫu thường.")
    by_checkpoint = defaultdict(list)
    for row in rows:
        by_checkpoint[row["checkpoint"]].append(row)
    summaries = {}
    for checkpoint in sorted(by_checkpoint):
        checkpoint_rows = by_checkpoint[checkpoint]
        block = _metrics(checkpoint_rows, ks)
        families = defaultdict(list)
        for row in checkpoint_rows:
            families[row["family"]].append(row)
        block["by_family"] = {family: _metrics(families[family], ks) for family in sorted(families)}
        summaries[checkpoint] = block
    return summaries
