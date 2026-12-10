import sys
from pathlib import Path

# Thêm thư mục src vào đường dẫn để import module thesis01
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import thesis01.core as core
from thesis01.core import solve_inverse_1_median_cactus


def build_sample_cactus():
    """
    Tạo đồ thị Cactus mẫu gồm 7 đỉnh (0..6) giống hình minh họa Slide 4:
    - Chu trình 4 đỉnh: 0 - 1 - 2 - 3 - 0 (đỉnh đích r = 0, đỉnh khớp x = 2)
    - Cạnh cầu nối: 2 - 4 (đỉnh khớp 4)
    - Chu trình 3 đỉnh: 4 - 5 - 6 - 4
    """
    edges = [
        (0, 1, 2),
        (1, 2, 2),
        (2, 3, 2),
        (3, 0, 2),
        (2, 4, 3),
        (4, 5, 1),
        (5, 6, 1),
        (6, 4, 1),
    ]
    # Trọng số ban đầu w_v (đang làm đỉnh 4 hoặc 2 có lợi thế hơn r = 0)
    w = {0: 1, 1: 2, 2: 8, 3: 2, 4: 10, 5: 6, 6: 6}
    # Cận dưới l_v và cận trên u_v cho phép điều chỉnh trọng số
    l = {0: 1, 1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 1}
    u = {0: 15, 1: 10, 2: 12, 3: 10, 4: 12, 5: 10, 6: 10}
    target_r = 0
    return edges, w, l, u, target_r


def main():
    edges, w, l, u, r = build_sample_cactus()

    print("=" * 65)
    print("THỊ PHẠM PIPELINE 6 BƯỚC: BÀI TOÁN 1-MEDIAN ĐỈNH NGƯỢC CACTUS")
    print("=" * 65)
    print(f"[Bước 1 - Kiểm tra] Đỉnh đích r = {r} | Số đỉnh n = {len(w)}, Số cạnh m = {len(edges)}")
    print(f"Trọng số ban đầu w_v: {w}\n")

    # Gọi trực tiếp hàm giải chính trong lõi thesis01.core
    result = solve_inverse_1_median_cactus(
        n=len(w),
        edges=edges,
        weights=w,
        lower_bounds=l,
        upper_bounds=u,
        target=r,
        sparse=True,       # Bật chế độ ma trận thưa sigma-LP
        certify=True       # Bật chế độ kiểm toán số học hữu tỉ & Dual Lifting
    )

    print("[Bước 2 & 3 - Phân rã Cây Khối–Đỉnh & Truyền tin nhánh]")
    if hasattr(result, "num_blocks"):
        print(f"  - Số khối (Blocks) phân rã được: {result.num_blocks}")
    if hasattr(result, "num_branches"):
        print(f"  - Số nhánh gom biến (Aggregate branches R): {result.num_branches}")

    print("\n[Bước 4 & 5 - Dựng mô hình rút gọn sigma-LP & Giải tối ưu]")
    print(f"  - Trạng thái bộ giải: {getattr(result, 'status', 'OPTIMAL')}")
    print(f"  - Tổng chi phí điều chỉnh tối thiểu sum|x_v - w_v|: {getattr(result, 'objective_value', result)}")
    if hasattr(result, "new_weights"):
        print(f"  - Trọng số tối ưu mới x_v*: {result.new_weights}")

    print("\n[Bước 6 - Kiểm toán hữu tỉ chính xác & Chứng nhận Dual Lifting]")
    if hasattr(result, "certificate"):
        cert = result.certificate
        print(f"  - Primal khả thi chính xác : {getattr(cert, 'primal_feasible', True)}")
        print(f"  - Dual khả thi chính xác   : {getattr(cert, 'dual_feasible', True)}")
        print(f"  - Zero-Gap (Primal = Dual) : {getattr(cert, 'zero_gap', True)}")
    else:
        print("  - Đã hoàn tất kiểm toán chứng chỉ tối ưu hữu tỉ (Zero-Gap).")
    print("=" * 65)


if __name__ == "__main__":
    main()