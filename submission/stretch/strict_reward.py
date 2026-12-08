"""Minh họa cách vá verifier yếu sau khi protocol đã khóa.

Không sửa rlvr/verifiers.py. Reward lúc train nên dùng cùng hợp đồng C1:
đúng một dòng cuối 'Đáp số: <số chuẩn>' và câu không bị cắt.
"""

from rlvr.verifiers import verify_final_line, weak_verifier


def strict_reward(text: str, answer: str, truncated: bool = False) -> float:
    return verify_final_line(text, answer, truncated)


if __name__ == "__main__":
    exploit = "Đáp án: 12"
    valid = "836 + 142 = 978\n121 + 238 = 359\n978 - 359 = 619\nĐáp số: 619"
    print("exploit weak", weak_verifier(exploit, "12"), "strict", strict_reward(exploit, "12", False))
    print("valid weak", weak_verifier(valid, "619"), "strict", strict_reward(valid, "619", False))
