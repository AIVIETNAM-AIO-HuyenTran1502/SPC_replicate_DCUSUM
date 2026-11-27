"""Thông số cố định của paper (Mục 4.1, Table 1)."""
import math

N = 4                          # số điểm mỗi profile
X_CODED = (-3.0, -1.0, 1.0, 3.0)
SXX = sum(x * x for x in X_CODED)   # = 20
B00, B10, SIGMA0 = 13.0, 2.0, 1.0
ARL0_TARGET = 200.0


def xi(n: int = N) -> float:
    """Xấp xỉ Var(ln MSE) theo Eq. (6) của paper."""
    v = n - 2
    return 2 / v + 2 / v**2 + 4 / (3 * v**3) - 16 / (15 * v**5)


XI = xi(N)                     # ≈ 1.6333
C_I = math.sqrt(N)             # δI -> số sd của b0 (b0 có sd σ0/√n)
C_S_THEORY = math.sqrt(SXX)    # δS -> số sd của b1 nếu dịch b1 = δS·σ0

# Dịch độ dốc được áp trên x CHƯA mã hóa x = (2, 4, 6, 8) (như Shiny app), x̄ = 5.
# Khi đó hệ số chặn ở tâm dữ liệu cũng dịch x̄·δS·σ0, tức zI dịch thêm √n·x̄·δS = 10·δS.
# Xác định ở Giai đoạn 1: khớp Table 3 trong 0.7% (results/p1_slope_check.csv).
X_UNCODED = (2.0, 4.0, 6.0, 8.0)
XBAR_UNCODED = sum(X_UNCODED) / N
CROSS_SI = math.sqrt(N) * XBAR_UNCODED   # = 10
# NGOẠI LỆ: Table 5 (dịch đồng thời) dùng dịch độ dốc trên x ĐÃ mã hóa (cross_SI = 0):
# 49/49 ô khớp trong 1.8%; với cross_SI = 10 lệch 36–80%. Dùng SCALE_TABLE5 cho Table 5.

# Table 1: giới hạn của 5 chart (I, S, E), đúng như in trong paper
LIMITS_PAPER = {
    "shewhart3": {"I": (-3.1401, 3.1389), "S": (-3.4131, 3.1419), "E": 1.4506},
    "ewma3": {"lam": 0.20, "I": 3.016, "S": 3.019, "E": 1.3723},
    "cusum3": {"k": 0.625, "I": 4.313, "S": 4.313, "E": 0.995},
    "dewma3": {"lam": 0.20, "I": 2.725, "S": 2.727, "E": 1.073},
    "dcusum3": {"k1": 1.0, "k2": 0.20,
                "I": (3.029, 11.786), "S": (3.029, 11.786), "E": (0.534, 2.535)},
}

# Giới hạn dùng để tái tạo: sửa 2 lỗi in (xác định ở Giai đoạn 1, results/p1_*.csv)
#  - Shewhart3 L_S dưới: in -3.4131 -> ARL0 giải tích 862; -3.1431 (đảo chữ số) -> 597 ≈ 591.39
#  - CUSUM3 h_E: in 0.995 -> ARL0 mô phỏng 737; 0.955 (đảo chữ số) -> ≈ 593 = 593.3
import copy as _copy
LIMITS = _copy.deepcopy(LIMITS_PAPER)
LIMITS["shewhart3"]["S"] = (-3.1431, 3.1419)
LIMITS["cusum3"]["E"] = 0.955

# Quy ước cài đặt xác định bằng ARL0 riêng (Giai đoạn 1):
#  - EWMA3: giới hạn dùng phương sai tiệm cận (ARL1 ở Table 6 loại bản chính xác: lệch tới 38%)
#  - DEWMA3: giới hạn dùng phương sai chính xác theo thời gian (ARL0 riêng: 618 so với 615;
#    bản tiệm cận cho 632 và 647 với chart E)
#  - EWMA3_E, DEWMA3_E: chặn dưới tại ln σ0² kiểu Kim et al. (2003) (DEWMA: chặn cả 2 tầng)
#  - Chart E của mọi chart: một phía (tăng), tâm ln σ0² (không hiệu chỉnh độ chệch), chia √ξ(n)
CHART_KW = {
    "ewma3": {"exact_var": False, "floor_E": True},
    "dewma3": {"exact_var": True, "floor_E": 2},
}

ARL0_INDIVIDUAL = {
    "shewhart3": {"I": 596.04, "S": 591.39, "E": 594.37},
    "ewma3": {"I": 584.7, "S": 584.6, "E": 584.4},
    "cusum3": {"I": 590.7, "S": 590.8, "E": 593.3},
    "dewma3": {"I": 615.2, "S": 616.8, "E": 617.5},
    "dcusum3": {"I": 581.63, "S": 581.71, "E": 575.67},
}

CHARTS = ["shewhart3", "ewma3", "cusum3", "dewma3", "dcusum3"]
