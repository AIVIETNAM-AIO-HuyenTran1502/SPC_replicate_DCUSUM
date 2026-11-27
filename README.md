# Tái tạo mô phỏng paper DCUSUM₃ bằng Python

Mã Python tái tạo các kết quả mô phỏng của paper *On data-driven profile monitoring using DCUSUM* (biểu đồ DCUSUM₃ giám sát profile tuyến tính): Table 1–7 và Figure 3–7, cùng phần thử tái tạo ứng dụng ở Mục 5 (Figure 9).

> Repo **không** chứa file PDF của paper (bản quyền thuộc nhà xuất bản). Hãy tự lấy bản của bạn nếu cần đối chiếu.

## Kết quả chính

- Table 1–5, Figure 3–7 tái tạo được trong sai số khoảng 2%. Table 6–7 khớp cho 4 chart, riêng Shewhart₃ lệch 4–9% (chưa giải thích được).
- Phải xác định 10 quy ước cài đặt mà paper không nêu hoặc in sai, trong đó có 2 lỗi in ở Table 1.
- Phần ứng dụng ở Mục 5 (Figure 9, bảng phát hiện) **không** tái tạo được bằng một bộ dữ liệu.

Chi tiết: [dcusum3/REPORT.md](dcusum3/REPORT.md) (tiếng Việt) và bản PDF [docs/Bao_cao_tai_tao_DCUSUM.pdf](docs/Bao_cao_tai_tao_DCUSUM.pdf).

## Cài đặt

Python 3.10 trở lên (đã chạy trên 3.12).

```
pip install -r requirements.txt
```

## Chạy

Mọi lệnh chạy từ thư mục gốc của repo, dạng `python -m`:

```
python -m dcusum3.tests.test_core            # kiểm tra nhanh
python -m dcusum3.run_all --quick            # ít lần lặp, ghi vào results_quick/, khoảng 5 phút
python -m dcusum3.run_all                    # toàn bộ, khoảng 35 phút
python -m dcusum3.experiments.p1_core arl0 1e6   # một giai đoạn riêng, số lần lặp là đối số
python -m dcusum3.experiments.p4_steady --plot-only   # vẽ lại hình từ CSV có sẵn
```

Kết quả đã sinh sẵn nằm trong `dcusum3/results/`; chỉ cần mở `dcusum3/REPORT.md` nếu không muốn chạy lại. `run_all` (không có `--quick`) sẽ ghi đè thư mục này.

### Thứ tự các bước của `run_all`

| Bước | Lệnh con | Làm gì | Sinh ra |
| --- | --- | --- | --- |
| tests | `tests.test_core` | kiểm tra lõi | log |
| p1 | `p1_core all 1e6` | ARL₀ của 5 chart, các quy ước cài đặt | `p1_*.csv` |
| p2 | `p2_zero_state 1e6` | Table 2–5 | `p2_table2..5.csv` |
| p3 | `p3_compare 1e6` | Table 6–7, Figure 3 | `p3_*.csv`, `p3_figure3.png` |
| p4 | `p4_steady 1e5` | Figure 4–7 (CED steady-state) | `p4_*.csv`, `p4_figure4..7.png` |
| p5 | `p5_application 4000` | ứng dụng Mục 5 | `p5_*.csv` |
| p6a | `p6_digitize_fig9` | số hóa Figure 9 | `targets/fig9_digitized.csv` |
| p6b | `p6_inverse ...` | dựng ngược Figure 9 (khoảng 18 phút) | `p6_inverse_*.csv` |
| p6c | `p6_analyze` | phân tích kết quả dựng ngược | `p6_analysis*.csv`, hình |
| p6d | `p6_hypotheses 20000` | thử cơ chế sinh dữ liệu khác | `p6_hypotheses.csv` |
| p7 | `p7_fair 5000` | thí nghiệm ứng dụng công bằng | `p7_fair*.csv` |

Các bước sau dùng kết quả hoặc hàm của bước trước (ví dụ p6c cần CSV của p6b), nên chạy cả chuỗi theo thứ tự hoặc dùng `run_all`. Nếu một bước lỗi, `run_all` dừng ngay; log từng bước nằm ở `<thư mục kết quả>/<bước>_log.txt`.

Chế độ `--quick` giảm số lần lặp và **bỏ qua p6b**, nên chạy riêng p6c sau đó sẽ thiếu CSV của p6b trong `results_quick/`.

Bước p6a đọc ảnh Figure 9 cắt từ paper (`latex_source_hinh_bang/fig9a.png`, `fig9b.png`), không có trong repo vì lý do bản quyền. Khi thiếu ảnh, `run_all` bỏ qua p6a và dùng `dcusum3/targets/fig9_digitized.csv` đã số hóa sẵn; các bước sau không bị ảnh hưởng. Muốn số hóa lại, tự đặt hai ảnh đó vào `latex_source_hinh_bang/` ở thư mục gốc repo rồi chạy `python -m dcusum3.experiments.p6_digitize_fig9`.

### Biến môi trường

| Biến | Ý nghĩa | Mặc định |
| --- | --- | --- |
| `DCUSUM3_JOBS` | số tiến trình song song | 6 |
| `DCUSUM3_RESULTS` | thư mục ghi kết quả | `dcusum3/results/` |

Mỗi tiến trình tốn bộ nhớ đáng kể; nếu gặp `MemoryError` hoặc `BrokenProcessPool`, hãy giảm `DCUSUM3_JOBS`. Trên Windows, đặt `PYTHONIOENCODING=utf-8` khi chuyển hướng output.

## Cấu trúc

```
dcusum3/
  config.py, sampler.py, charts.py, engine.py, metrics.py   lõi mô phỏng
  experiments/   p1..p7: từng giai đoạn (ARL0, Table 2-7, Figure 3-7, Mục 5, dựng ngược Figure 9)
  targets/       số liệu đích chép từ paper (Table 1-7, số hóa Figure 4-7 và 9)
  tests/         test_core.py
  results/       CSV, log, hình đã sinh ra (chạy đầy đủ)
  REPORT.md      báo cáo tổng hợp
docs/            báo cáo PDF và mã LaTeX (biên dịch bằng xelatex hai lần)
```

Thư mục `targets/` là số liệu chép tay hoặc số hóa từ hình của paper, dùng để đối chiếu; xem `targets/NOTES.md`.
