"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_RANK = {"heldout": 0, "dev": 1, "train_pool": 2}
_TASK_SPLITS = frozenset(_SPLIT_RANK)


def _require_int(value, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Tham số nguyên không hợp lệ.")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError("Tham số nguyên ngoài miền.")
    return value


def _canonical(node):
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left_text, right_text = _canonical(left), _canonical(right)
    if op in "+*" and right_text < left_text:
        left_text, right_text = right_text, left_text
    return f"({left_text}{op}{right_text})"


class _ExprParser:
    def __init__(self, text):
        self.text = text
        self.length = len(text)
        self.index = 0

    def parse(self):
        node = self._expr()
        self._skip()
        if self.index != self.length:
            raise ValueError("Biểu thức còn ký tự thừa.")
        return node

    def _skip(self):
        while self.index < self.length and self.text[self.index].isspace():
            self.index += 1

    def _peek(self):
        self._skip()
        if self.index >= self.length:
            return ""
        return self.text[self.index]

    def _expr(self):
        node = self._term()
        while self._peek() in {"+", "-"}:
            op = self.text[self.index]
            self.index += 1
            node = (op, node, self._term())
        return node

    def _term(self):
        node = self._factor()
        while self._peek() == "*":
            self.index += 1
            node = ("*", node, self._factor())
        return node

    def _factor(self):
        self._skip()
        if self.index >= self.length:
            raise ValueError("Biểu thức thiếu toán hạng.")
        char = self.text[self.index]
        if char == "(":
            self.index += 1
            node = self._expr()
            if self._peek() != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            self.index += 1
            return node
        if char == "-":
            self.index += 1
            return -self._number()
        if char.isascii() and char.isdigit():
            return self._number()
        raise ValueError("Ký tự hoặc toán tử ngoài miền.")

    def _number(self):
        self._skip()
        start = self.index
        while self.index < self.length and self.text[self.index].isascii() and self.text[self.index].isdigit():
            self.index += 1
        if start == self.index:
            raise ValueError("Thiếu literal số nguyên.")
        return int(self.text[start:self.index])


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là str.")
    return _canonical(_ExprParser(expr).parse())


def _task_row(row):
    if not isinstance(row, dict):
        raise ValueError("Mỗi bài phải là dict.")
    task_id, family, expr, prompt, split = (row.get("id"), row.get("family"), row.get("expr"),
                                             row.get("prompt"), row.get("split"))
    if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(expr, str) or split not in _TASK_SPLITS:
        raise ValueError("expr hoặc split không hợp lệ.")
    if not isinstance(prompt, list) or any(not isinstance(message, dict) for message in prompt):
        raise ValueError("prompt phải là danh sách message.")
    try:
        fingerprint = expr_fingerprint(expr)
        digest = prompt_hash(prompt)
    except (TypeError, ValueError) as error:
        raise ValueError("expr hoặc prompt không hợp lệ.") from error
    return fingerprint, digest


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    try:
        heldout = set(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families không hợp lệ.") from error
    if any(not isinstance(name, str) or not name for name in heldout):
        raise ValueError("Tên họ held-out không hợp lệ.")
    prepared = []
    for row in rows:
        fingerprint, digest = _task_row(row)
        if row["family"] not in heldout and row["split"] == "heldout":
            raise ValueError("Họ ngoài held-out phải thuộc train_pool hoặc dev.")
        prepared.append((row, fingerprint, digest))

    def sort_key(item):
        row = item[0]
        blob = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return row["id"], _SPLIT_RANK[row["split"]], blob

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for row, fingerprint, digest in sorted(prepared, key=sort_key):
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        destination = "heldout" if row["family"] in heldout else row["split"]
        splits[destination].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    _require_int(G, 1, None)
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_rows(passrates):
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    seen = set()
    checked = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id or task_id in seen:
            raise ValueError("id passrate thiếu, rỗng hoặc trùng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        _require_int(count, 0, 8)
        if "n" in row:
            _require_int(row["n"], 8, 8)
        seen.add(task_id)
        checked.append(row)
    return checked


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    _require_int(n, 0, None)
    _require_int(lo, 0, 8)
    _require_int(hi, 0, 8)
    if lo > hi:
        raise ValueError("lo không được lớn hơn hi.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    rows = _passrate_rows(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in rows if lo <= row["c"] <= hi), key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài trong miền c đã chọn.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    buckets = {}
    for row in eligible:
        buckets.setdefault(row["family"], []).append(row["id"])
    families = sorted(buckets)
    cursors = dict.fromkeys(families, 0)
    selected = []
    while len(selected) < n:
        for family in families:
            cursor = cursors[family]
            if cursor >= len(buckets[family]):
                continue
            selected.append(buckets[family][cursor])
            cursors[family] = cursor + 1
            if len(selected) == n:
                break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    rows = _passrate_rows(passrates)
    if not isinstance(ids, list) or any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise ValueError("ids phải là list str khác rỗng.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị trùng.")
    if not ids:
        _require_int(G, 1, None)
        return 0.0
    counts = {row["id"]: row["c"] for row in rows}
    missing = [task_id for task_id in ids if task_id not in counts]
    if missing:
        raise ValueError("Thiếu ID trong passrates.")
    return sum(zero_std_prob(counts[task_id] / 8, G) for task_id in ids) / len(ids)
