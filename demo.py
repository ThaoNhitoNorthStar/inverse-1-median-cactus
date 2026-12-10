import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = str(ROOT / "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC

import networkx as nx
from thesis01 import solve_inverse_cactus


def main():
    print("=" * 65)
    print("THỊ PHẠM PIPELINE 6 BƯỚC: BÀI TOÁN 1-MEDIAN ĐỈNH NGƯỢC CACTUS")
    print("=" * 65)

    # Đồ thị Cactus mẫu 7 đỉnh (1 chu trình 4 đỉnh + 1 cạnh cầu + 1 chu trình 3 đỉnh)
    G = nx.Graph()
    edges = [
        (0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0),  # Chu trình 4 đỉnh chứa r = 0
        (2, 4, 3.0),                                         # Cạnh cầu nối tại đỉnh khớp 2-4
        (4, 5, 1.0), (5, 6, 1.0), (6, 4, 1.0),               # Chu trình 3 đỉnh
    ]
    for u, v, d in edges:
        G.add_edge(u, v, length=d, weight=d)

    w = {0: 1.0, 1: 2.0, 2: 8.0, 3: 2.0, 4: 10.0, 5: 6.0, 6: 6.0}
    l = {0: 1.0, 1: 1.0, 2: 2.0, 3: 1.0, 4: 2.0, 5: 1.0, 6: 1.0}
    u_bound = {0: 15.0, 1: 10.0, 2: 12.0, 3: 10.0, 4: 12.0, 5: 10.0, 6: 10.0}
    target_r = 0

    print(f"[Bước 1 - Kiểm tra] Đỉnh đích r = {target_r} | n = {G.number_of_nodes()} đỉnh, m = {G.number_of_edges()} cạnh")
    print(f"  - Trọng số ban đầu w_v : {w}")
    print(f"  - Giới hạn [l_v, u_v]  : l = {l} | u = {u_bound}\n")

    print("[Bước 2 -> 6] Chạy bộ kiểm thử chứng nhận & kiểm toán hữu tỉ (pytest)...\n")
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_certification.py", "-v"], check=False)


if __name__ == "__main__":
    main()
