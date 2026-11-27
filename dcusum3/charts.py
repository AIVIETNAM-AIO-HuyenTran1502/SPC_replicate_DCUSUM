"""Năm chart, vector hóa theo replicate.

Mỗi chart nhận thống kê chuẩn hóa (zI, zS, eE) từ sampler, giữ trạng thái
cho các replicate còn hoạt động, trả về mảng bool "báo động" ở mỗi bước.
`params` chọn tham số được giám sát ("ISE" = cả ba; "I" = chỉ intercept, dùng
để đo ARL0 riêng). Chart phương sai (E) chỉ giám sát phía tăng, trừ khi
`two_sided_E=True`.
"""
import math
import numpy as np

from . import config as C


class Chart:
    def __init__(self, m, params="ISE", two_sided_E=False):
        self.params = params
        self.two_sided_E = two_sided_E
        self.state = {}
        self._init(m)

    def compress(self, keep):
        for k, v in self.state.items():
            self.state[k] = v[keep]

    def reset(self, mask):
        """Đặt lại trạng thái về 0 cho các replicate trong mask (reset sau tín hiệu)."""
        for v in self.state.values():
            v[mask] = 0.0

    def zstat(self):
        """Thống kê chuẩn hóa hiện tại = max_tham số (thống kê / giới hạn); > 1 là báo động."""
        return np.max([self._z(p) for p in self.params], axis=0)

    def step(self, zI, zS, eE):
        alarm = None
        for p, x in (("I", zI), ("S", zS), ("E", eE)):
            if p in self.params:
                a = self._step_param(p, x)
                alarm = a if alarm is None else (alarm | a)
        return alarm


class Shewhart3(Chart):
    def __init__(self, m, params="ISE", lim=None, **kw):
        self.lim = lim or C.LIMITS["shewhart3"]
        super().__init__(m, params, **kw)

    def _init(self, m):
        pass

    def _step_param(self, p, x):
        self.state[p] = x
        if p == "E":
            L = self.lim["E"]
            return (x > L) | (x < -L) if self.two_sided_E else x > L
        lo, hi = self.lim[p]
        return (x < lo) | (x > hi)

    def reset(self, mask):
        pass

    def _z(self, p):
        x = self.state[p]
        if p == "E":
            L = self.lim["E"]
            return np.abs(x) / L if self.two_sided_E else x / L
        lo, hi = self.lim[p]
        return np.maximum(x / hi, x / lo)


class EWMA3(Chart):
    def __init__(self, m, params="ISE", lim=None, exact_var=False, floor_E=False, **kw):
        self.floor_E = floor_E     # kiểu Kim et al. (2003): EWMA_E = max(·, ln σ0²)
        self.lim = lim or C.LIMITS["ewma3"]
        self.lam = self.lim["lam"]
        self.exact_var = exact_var
        self.t = 0
        super().__init__(m, params, **kw)

    def _init(self, m):
        for p in self.params:
            self.state[p] = np.zeros(m)

    def _factor(self):
        lam = self.lam
        f = lam / (2 - lam)
        if self.exact_var:
            f *= 1 - (1 - lam) ** (2 * self.t)
        return math.sqrt(f)

    def step(self, zI, zS, eE):
        self.t += 1
        return super().step(zI, zS, eE)

    def _step_param(self, p, x):
        z = self.state[p]
        z *= 1 - self.lam
        z += self.lam * x
        if p == "E" and self.floor_E:
            np.maximum(z, 0.0, out=z)
        b = self.lim[p] * self._factor()
        if p == "E" and not self.two_sided_E:
            return z > b
        return np.abs(z) > b

    def _z(self, p):
        z, b = self.state[p], self.lim[p] * self._factor()
        return z / b if (p == "E" and not self.two_sided_E) else np.abs(z) / b


class DEWMA3(Chart):
    def __init__(self, m, params="ISE", lim=None, exact_var=False, floor_E=0, **kw):
        self.floor_E = floor_E     # 0: không chặn; 1: chặn tầng 2; 2: chặn cả hai tầng
        self.lim = lim or C.LIMITS["dewma3"]
        lam = self.lam = self.lim["lam"]
        # phương sai tiệm cận của EWMA kép (λ1 = λ2 = λ), theo paper
        self.f_inf = math.sqrt(lam**4 * (1 + (1 - lam) ** 2) / (1 - (1 - lam) ** 2) ** 3)
        self.f = self.f_inf
        self.exact_var = exact_var
        self.t = 0
        self._acc = 0.0      # Σ_{j<t} (j+1)²(1-λ)^{2j}
        super().__init__(m, params, **kw)

    def step(self, zI, zS, eE):
        self.t += 1
        if self.exact_var:
            j = self.t - 1
            self._acc += (j + 1) ** 2 * (1 - self.lam) ** (2 * j)
            self.f = math.sqrt(self.lam**4 * self._acc)
        return super().step(zI, zS, eE)

    def _init(self, m):
        for p in self.params:
            self.state[p + "1"] = np.zeros(m)
            self.state[p + "2"] = np.zeros(m)

    def _step_param(self, p, x):
        lam = self.lam
        z1, z2 = self.state[p + "1"], self.state[p + "2"]
        z1 *= 1 - lam
        z1 += lam * x
        if p == "E" and self.floor_E >= 2:
            np.maximum(z1, 0.0, out=z1)
        z2 *= 1 - lam
        z2 += lam * z1
        if p == "E" and self.floor_E >= 1:
            np.maximum(z2, 0.0, out=z2)
        b = self.lim[p] * self.f
        if p == "E" and not self.two_sided_E:
            return z2 > b
        return np.abs(z2) > b

    def _z(self, p):
        z2, b = self.state[p + "2"], self.lim[p] * self.f
        return z2 / b if (p == "E" and not self.two_sided_E) else np.abs(z2) / b


def _cusum_update(cp, cm, x, k, h, upper_only):
    np.maximum(cp + x - k, 0.0, out=cp)
    a = cp > h
    if not upper_only:
        np.maximum(cm - x - k, 0.0, out=cm)
        a |= cm > h
    return a


class CUSUM3(Chart):
    def __init__(self, m, params="ISE", lim=None, **kw):
        self.lim = lim or C.LIMITS["cusum3"]
        super().__init__(m, params, **kw)

    def _init(self, m):
        for p in self.params:
            self.state[p + "p"] = np.zeros(m)
            self.state[p + "m"] = np.zeros(m)

    def _step_param(self, p, x):
        up = p == "E" and not self.two_sided_E
        k = self.lim.get("k" + p, self.lim["k"])     # cho phép k riêng cho từng tham số
        return _cusum_update(self.state[p + "p"], self.state[p + "m"], x, k, self.lim[p], up)

    def _z(self, p):
        h = self.lim[p]
        return np.maximum(self.state[p + "p"], self.state[p + "m"]) / h


class DCUSUM3(Chart):
    """Hai CUSUM (k' lớn, k'' nhỏ) cho mỗi tham số; 10 thống kê, nối bằng OR."""

    def __init__(self, m, params="ISE", lim=None, **kw):
        self.lim = lim or C.LIMITS["dcusum3"]
        super().__init__(m, params, **kw)

    def _init(self, m):
        for p in self.params:
            for s in ("p1", "m1", "p2", "m2"):
                self.state[p + s] = np.zeros(m)

    def _step_param(self, p, x):
        up = p == "E" and not self.two_sided_E
        h1, h2 = self.lim[p]
        st = self.state
        a = _cusum_update(st[p + "p1"], st[p + "m1"], x, self.lim["k1"], h1, up)
        a |= _cusum_update(st[p + "p2"], st[p + "m2"], x, self.lim["k2"], h2, up)
        return a

    def _z(self, p):
        h1, h2 = self.lim[p]
        st = self.state
        return np.maximum(np.maximum(st[p + "p1"], st[p + "m1"]) / h1,
                          np.maximum(st[p + "p2"], st[p + "m2"]) / h2)


REGISTRY = {"shewhart3": Shewhart3, "ewma3": EWMA3, "cusum3": CUSUM3,
            "dewma3": DEWMA3, "dcusum3": DCUSUM3}


def make(name, m, params="ISE", paper_defaults=True, **kw):
    """Tạo chart. Mặc định áp các quy ước đã xác định (config.CHART_KW);
    tham số truyền vào ghi đè mặc định. paper_defaults=False: bản "ngây thơ"."""
    base = dict(C.CHART_KW.get(name, {})) if paper_defaults else {}
    base.update(kw)
    return REGISTRY[name](m, params=params, **base)
