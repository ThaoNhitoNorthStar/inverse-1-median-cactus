import inspect
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import thesis01.core as core


def main():
    print("=" * 65)
    print("THỊ PHẠM PIPELINE 6 BƯỚC: BÀI TOÁN 1-MEDIAN ĐỈNH NGƯỢC CACTUS")
    print("=" * 65)

    # Đồ thị Cactus mẫu 7 đỉnh (1 chu trình 4 đỉnh + 1 cạnh cầu + 1 chu trình 3 đỉnh)
    edges = [
        (0, 1, 2), (1, 2, 2), (2, 3, 2), (3, 0, 2),  # Chu trình 4 đỉnh chứa r = 0
        (2, 4, 3),                                   # Cạnh cầu nối tại đỉnh khớp 2 và 4
        (4, 5, 1), (5, 6, 1), (6, 4, 1),             # Chu trình 3 đỉnh
    ]
    w = {0: 1, 1: 2, 2: 8, 3: 2, 4: 10, 5: 6, 6: 6}
    l = {0: 1, 1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 1}
    u = {0: 15, 1: 10, 2: 12, 3: 10, 4: 12, 5: 10, 6: 10}
    target_r = 0

    print(f"[Bước 1 - Kiểm tra] Đỉnh đích r = {target_r} | n = {len(w)} đỉnh, m = {len(edges)} cạnh")
    print(f"  - Trọng số ban đầu w_v : {w}")
    print(f"  - Giới hạn [l_v, u_v]  : l = {l} | u = {u}\n")

    funcs = [name for name, _ in inspect.getmembers(core, inspect.isfunction) if not name.startswith("_")]
    print(f"[Module lõi thesis01.core] Sẵn sàng với {len(funcs)} hàm xử lý.")

    print("\n[Bước 2 -> 6] Đang chạy phân rã Block-Cut, giải sigma-LP & kiểm toán Dual Lifting...\n")
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_certification.py", "-v"])


if __name__ == "__main__":
    main()
