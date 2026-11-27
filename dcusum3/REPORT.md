# Tái tạo kết quả paper DCUSUM₃: báo cáo tổng hợp

Paper: *On data-driven profile monitoring using memory-type control charts* (DCUSUM₃, giám sát profile tuyến tính).
Thực hiện: 2026-11-26. Mã nguồn: thư mục `dcusum3/` (Python 3.12, numpy, scipy, pandas, matplotlib; không cần numba).

## 1. Tóm tắt

**Toàn bộ phần mô phỏng của paper (Table 1–7, Figure 3–7) tái tạo được trong sai số khoảng 2%, ngoại trừ Shewhart₃. Phần ứng dụng (Mục 5, Figure 9, bảng phát hiện, ma trận nhầm lẫn) không tái tạo được.** Để khớp, phải xác định 10 quy ước cài đặt mà paper không nêu hoặc in sai (Mục 2).

| Kết quả của paper | Số điểm kiểm | Mức tái tạo | Ghi chú |
| --- | --- | --- | --- |
| Table 1: ARL₀ riêng và tổng của 5 chart | 20 | **Đạt** 20/20, lệch ≤ 1,4% | Sau khi sửa 2 lỗi in (quy ước #6, #7) |
| Table 2–4: DCUSUM₃ (intercept, slope, phương sai) | 123 | **Đạt** 123/123 (ARL, SDRL, 7 phân vị) | Lệch ARL lớn nhất 1,8% |
| Table 5: DCUSUM₃, dịch đồng thời | 49 | **Đạt** 49/49 | Dùng quy ước δ_S khác Table 3 (#3) |
| Table 6–7: 5 chart × 3 tham số × 11 mức δ | 165 | **Đạt** 130/132 cho 4 chart; Shewhart₃ 11/33 | Shewhart₃ lệch 4–9%, chưa giải thích được |
| Table 6: EQL, RARL, PCI, RMI | 60 | **Đạt** cho 4 chart (lệch ≤ 0,07) | RMI là tổng, không phải trung bình (#8) |
| Figure 3 | — | **Đạt** (vẽ lại: `results/p3_figure3.png`) | |
| Figure 4–7: CED steady-state | 83 điểm đọc từ hình | **Đạt** 83/83 trong 5% (74 trong 1%) | DEWMA₃ trong hình khác Table 6 (#9) |
| Mục 5: bảng phát hiện, ma trận nhầm lẫn, Figure 9 | 1000–200 000 bộ dữ liệu; 625 điểm số hóa | **Không tái tạo được với một bộ dữ liệu** | Xác suất ≈ 0 (Phụ lục E). Figure 9 chỉ khớp được bằng *hai* bộ dữ liệu khác nhau (Phụ lục F). Không cơ chế sinh dữ liệu nào trong 45 cấu hình tái tạo được cả 5 chart cùng lúc (Phụ lục G) |

Tổng cộng có khoảng 9 600 cấu hình mô phỏng. Mỗi điểm bảng chạy 10⁶ lần lặp, mỗi điểm CED chạy 10⁵ lần lặp. Thời gian chạy lại toàn bộ khoảng 15 phút trên 6 tiến trình.

## 2. Mười quy ước cài đặt đã xác định

Mỗi quy ước được chọn vì nó là **biến thể duy nhất khớp** số của paper; các biến thể khác lệch rõ rệt. Bằng chứng chi tiết nằm ở các phụ lục.

| # | Quy ước | Bằng chứng chính | Paper nói gì |
| --- | --- | --- | --- |
| 1 | Chart phương sai: (ln MSE − ln σ₀²)/√ξ(n), **không hiệu chỉnh độ chệch** (E[ln MSE] ≈ −0,58 khi n = 4), chỉ một phía | ARL₀ Shewhart_E 592,7 so với 594,4; bản hiệu chỉnh cho ARL₀ 22–40 | Shewhart₃ ghi \|Z\| (hai phía) |
| 2 | δ_S áp trên **x chưa mã hóa (2, 4, 6, 8)**: zI dịch thêm 10·δ_S | Table 3 khớp 41/41; mô hình dịch thuần b₁ không có hệ số thang cố định | Định nghĩa trên mô hình mã hóa |
| 3 | **Table 5 và Figure 7** dùng δ_S trên **x đã mã hóa** | 49/49 ô khớp; quy ước #2 lệch 36–80% | Không nêu; δ_S ở hai nhóm bảng khác nghĩa |
| 4 | EWMA₃: giới hạn **tiệm cận**; EWMA_E **chặn dưới tại ln σ₀²** (Kim et al., 2003) | ARL₀ 590,5 so với 584,4; không chặn thì ARL₀ = 4827 | Không nêu việc chặn |
| 5 | DEWMA₃ (Table 6): giới hạn **chính xác theo thời gian**; DEWMA_E chặn dưới ở **cả hai tầng** | ARL₀ 617 so với 615; Table 6 khớp 32/33 | Ghi công thức tiệm cận |
| 6 | **Lỗi in Table 1:** h_E của CUSUM₃ là **0,955** (in 0,995) | 0,995 cho ARL₀ 737; 0,955 cho 593,4 (paper 593,3) | |
| 7 | **Lỗi in Table 1:** L_S dưới của Shewhart₃ là **−3,1431** (in −3,4131) | Giải tích: 862 so với 597 (paper 591,4) | |
| 8 | EQL, RARL lấy trung bình trên 10 mức có dịch (bỏ IC); **RMI là tổng** | RMI bản tổng khớp (sai số ≤ 0,18 do làm tròn), bản trung bình lệch tới 24 | Eq. (20) có hệ số 1/(d+1) |
| 9 | **DEWMA₃ trong Figure 4–7** dùng giới hạn **tiệm cận**, L nhân 0,987 cho ARL₀ = 200 | δ_I = 1, τ = 1: 5,33 (hình) so với 5,33 (bản này) và 2,64 (bản Table 6) | Không nêu; hai phiên bản DEWMA₃ khác nhau |
| 10 | Figure 5 dùng quy ước #2; Figure 7 dùng quy ước #3 | Khớp các điểm đọc từ hình | |

Trong code, các quy ước nằm ở `config.py` (`LIMITS`, `CHART_KW`, `CROSS_SI`) và `sampler.py` (`Scale`, `SCALE_TABLE5`); DEWMA₃ bản hình nằm ở `experiments/p4_steady.py`. Giới hạn đúng như in trong paper được giữ ở `config.LIMITS_PAPER`.

## 3. Khẳng định của paper và kết quả tái tạo

| Khẳng định của paper | Kết quả tái tạo | Phụ lục |
| --- | --- | --- |
| DCUSUM₃ giữ đúng ARL₀ = 200 | **Đúng** (200,2 ± 0,2) | A |
| DCUSUM₃ có EQL, RMI thấp hơn Shewhart₃, EWMA₃, CUSUM₃ | **Đúng** ở intercept. **Ngang** EWMA₃ và CUSUM₃ ở slope (EQL 0,12). **Sai ở phương sai**: Shewhart₃ tốt hơn (EQL 16,38 < 17,07) | C |
| DEWMA₃ là benchmark ở zero-state | **Đúng** theo Table 6, nhưng **chủ yếu nhờ giới hạn chính xác**. Bản tiệm cận (dùng trong hình) chậm gấp đôi ở δ_I = 1, τ = 1 | C, D |
| DCUSUM₃ có SDRL thấp (ổn định) | **Đúng** ở dịch nhỏ (δ_I = 0,2: 27,8 so với 40,4 của DEWMA₃) | C |
| Steady-state, intercept: DCUSUM₃ tốt nhất ở δ_I = 0,2 và δ_I ≥ 1,2 | **Đúng** (DCUSUM₃ thắng 12/15 ô ở τ = 1 và 11/15 ô ở τ = 50); CUSUM₃ nhỉnh hơn ở 0,6–1,0 | D |
| Steady-state, slope: DCUSUM₃ tốt nhất từ δ_S ≥ 0,15 | **Sai**: ranh giới thực tế là δ_S ≥ 0,225 | D |
| Steady-state, phương sai: DCUSUM₃ tốt nhất mọi panel | **Đúng** (15/15 ô) | D |
| Steady-state, dịch đồng thời: DCUSUM₃ ngắn nhất trên phần lớn lưới | **Sai**: DCUSUM₃ thắng 11/35 ô, DEWMA₃ thắng 20/35 ô | D |
| Ứng dụng: DCUSUM₃ phát hiện nhiều và sớm nhất, AR = 0,72 / 0,58 / 0,58 / 0,62 | **Không tái tạo được**: với δ = 0,02, số tín hiệu chỉ ở mức báo động giả và AR ≈ 0,50. Thí nghiệm làm lại công bằng: khẳng định **chỉ đúng khi chạy liên tục**, và đó là nhờ báo động kéo dài từ khối trước; khi khởi động lại ở mỗi khối, DCUSUM₃ thắng 0–1/16 ô | E, H |

## 4. Điểm còn mở

1. **Shewhart₃ khi có dịch chuyển lệch 4–9%.** ARL₀ khớp sau khi sửa lỗi in, mô phỏng trùng công thức giải tích, nhưng Table 6 cho thấy paper có Shewhart₃ nhạy hơn với dịch I, S và kém nhạy hơn với dịch phương sai. Chưa tìm ra cách cài đặt nào khớp đồng thời ARL₀ và ARL₁. Không ảnh hưởng tới các kết luận về DCUSUM₃, trừ một điểm: ở phương sai, Shewhart₃ tái tạo còn *tốt hơn* bản của paper.
2. **Mục 5:** dựng ngược Figure 9 (Phụ lục F) cho thấy 5 panel **không thể đến từ cùng một bộ dữ liệu**. Shewhart₃/EWMA₃/DEWMA₃ khớp một bộ dữ liệu A. CUSUM₃/DCUSUM₃ khớp một bộ dữ liệu B *có reset sau tín hiệu*, trong đó mọi đỉnh đều là cú tăng phương sai (MSE gấp 28 lần đến 1,9·10⁶ lần) mà bộ A không có. Cần tác giả giải thích (khả năng cao: các chart được chạy trên dữ liệu khác nhau, hoặc chart phương sai của CUSUM₃/DCUSUM₃ bị cài sai).
3. Một số giá trị trong paper tự mang sai số Monte Carlo cỡ 1–2% (ví dụ Table 2, δ_I = 0,10: 103,5 so với 105,4 ± 0,09). Đây là lý do dung sai được đặt ở 2% thay vì 3 lần sai số chuẩn.

## 5. Hệ quả cho danh sách review

Đã đưa vào danh sách review (tài liệu .docx, không đưa lên repo).

- **Mới:** 2 lỗi in ở Table 1 (#6, #7); RMI là tổng (#8); hai phiên bản DEWMA₃ (#5, #9); hai định nghĩa δ_S (#2, #3, #10); các chi tiết chưa nêu (chặn dưới EWMA_E/DEWMA_E, giới hạn tiệm cận và chính xác).
- **Đã giải thích:** "đơn vị độ dốc ứng với Sxx ≈ 100" là do δ_S áp trên x chưa mã hóa. Đây vẫn là lỗi mô tả.
- **Đã định lượng:** "Shewhart₃ tốt hơn ở phương sai", "δ_S ≥ 0,15 thực tế ≈ 0,2" (chính xác là 0,225), "dịch đồng thời", và "Mục 5 không hợp lý" (xác suất ≈ 0).

## 6. Cấu trúc mã và cách chạy lại

```
dcusum3/
  config.py        thông số, giới hạn (LIMITS, LIMITS_PAPER), quy ước (CHART_KW, CROSS_SI)
  sampler.py       sinh (zI, zS, eE) trực tiếp; Shift, Scale, SCALE_TABLE5
  charts.py        5 chart vector hóa; step(), zstat(), reset()
  engine.py        RL/CED song song (ProcessPool, số ngẫu nhiên chung theo seed)
  metrics.py       ARL, SDRL, phân vị, EQL, RARL, RMI
  targets/         giá trị đích chép từ paper (+ fig4_7_digitized.csv đọc bằng mắt)
  experiments/     p1_core, p1_variants, p2_zero_state, p3_compare, p4_steady, p5_application
  tests/           test_core.py
  results/         CSV, log, hình
  run_all.py       chạy lại toàn bộ
```

```
cd <thư mục gốc của repo>
python -m dcusum3.run_all            # toàn bộ, khoảng 15 phút
python -m dcusum3.run_all --quick    # bản nhanh (ít lần lặp), ghi vào results_quick/, khoảng 5 phút
```

Từng giai đoạn chạy riêng được, xem lệnh ở cuối mỗi phụ lục. Biến môi trường `DCUSUM3_JOBS` đặt số tiến trình (mặc định 6, vì máy chỉ còn khoảng 3 GB RAM trống).

---

# Phụ lục: chi tiết từng giai đoạn

Các phụ lục A–E ứng với Giai đoạn 1–5. Phụ lục F là phần dựng ngược Figure 9; phụ lục G thử các cơ chế sinh dữ liệu thay thế; phụ lục H làm lại thí nghiệm ứng dụng một cách công bằng.

## Phụ lục A: Giai đoạn 0–1 (lõi, ARL₀, cổng kiểm tra)

Giá trị đích chép từ ảnh Table 1–7 nằm trong `targets/` (ghi chú cách đọc: `targets/NOTES.md`).

### Kết luận Giai đoạn 1

**Cổng Giai đoạn 1: ĐẠT.** DCUSUM₃ khớp paper trong khoảng 2% ở mọi điểm đã kiểm (thường dưới 0,5%), kể cả SDRL, MDRL và phân vị:
- 3 ARL₀ riêng và ARL₀ tổng
- 8 điểm Table 2 và 11 điểm Table 3
- 6 điểm Table 4 và 5 ô Table 5 (một lượt chạy thử riêng đã kiểm đủ 49/49 ô ở 3·10⁵ lần lặp)
- 12 điểm Table 6

Ba đối thủ EWMA₃, CUSUM₃, DEWMA₃ cũng khớp, ngoại trừ một ô. Riêng Shewhart₃ còn lệch 3–7% khi có dịch chuyển (xem "Còn mở").

Muốn khớp được, phải gỡ 7 quy ước mà paper không nêu rõ hoặc in sai. Bảng dưới liệt kê các quy ước này.

### Quy ước #1–#7 (chi tiết)

| # | Quy ước | Bằng chứng | Mô tả trong paper |
| --- | --- | --- | --- |
| 1 | Chart phương sai: thống kê (ln MSE − ln σ₀²)/√ξ(n), **không hiệu chỉnh độ chệch** E[ln MSE] ≈ −0,58, chỉ giám sát phía tăng | Shewhart_E giải tích 592,7 so với 594,4; DCUSUM_E 575,0 so với 575,7. Bản có hiệu chỉnh chỉ cho ARL₀ 22–40 | Đúng như Eq. (6), nhưng Shewhart₃ ghi \|Z\| (hai phía) |
| 2 | **Dịch độ dốc áp trên x chưa mã hóa** x = (2, 4, 6, 8). Hệ số chặn ở tâm dữ liệu cũng dịch 5·δ_S, nên zI dịch thêm 10·δ_S | Table 3: 11/11 điểm khớp trong 0,5%. Mô hình dịch thuần b₁ cho c_S "ước lượng" trôi từ 10,6 về 10,1, tức là sai | Mục 3.1 định nghĩa δ_S = (B₁ − B₁₀)/σ₀ trên mô hình mã hóa |
| 3 | **Ngoại lệ: Table 5 dùng x đã mã hóa** (không kéo theo hệ số chặn) | 49/49 ô khớp trong 1,8%. Dùng quy ước #2 thì lệch 36–80% | Không nêu. Vì vậy δ_S ở Table 5 không cùng nghĩa với δ_S ở Table 3 và Table 6 |
| 4 | EWMA₃: giới hạn theo **phương sai tiệm cận**. EWMA_E **chặn dưới tại ln σ₀²** (kiểu Kim et al., 2003) | ARL₀ 590,5 so với 584,4; Table 6: 12/12 điểm trong 1,6%. Bản không chặn cho ARL₀ 4827, bản phương sai chính xác lệch tới 38% ở dịch lớn | Không nêu việc chặn dưới |
| 5 | DEWMA₃: giới hạn theo **phương sai chính xác theo thời gian**. DEWMA_E chặn dưới tại ln σ₀² ở **cả hai tầng** | ARL₀ 617/621/617 so với 615/617/618; Table 6: 11/12 điểm. Bản tiệm cận cho 632, và 647 với chart E | Paper ghi công thức phương sai tiệm cận |
| 6 | **Lỗi in Table 1: CUSUM₃ h_E = 0,955** (in 0,995) | h = 0,995 cho ARL₀ 737; h = 0,955 cho 593,4 so với 593,3 | Hai chữ số bị đảo |
| 7 | **Lỗi in Table 1: Shewhart₃ L_S dưới = −3,1431** (in −3,4131) | Giải tích: −3,4131 cho 862, −3,1431 cho 597 (paper 591,4) | Hai chữ số bị đảo |

Các quy ước nằm trong `config.py` (`LIMITS`, `CHART_KW`, `CROSS_SI`) và `sampler.py` (`Scale`, `SCALE_TABLE5`). Giới hạn đúng như in trong paper được giữ ở `config.LIMITS_PAPER`.

### Kết quả chính (10⁶ lần lặp)

ARL₀, mô phỏng so với Table 1 (ARL₀ riêng) và Table 6 (ARL₀ tổng):

| Chart | I | S | E | Tổng |
| --- | --- | --- | --- | --- |
| Shewhart₃ | 590,3 / 596,0 | 598,2 / 591,4 | 592,6 / 594,4 | 198,1 / 200,5 |
| EWMA₃ | 587,4 / 584,7 | 592,5 / 584,6 | 590,5 / 584,4 | 199,5 / 200,6 |
| CUSUM₃ | 591,2 / 590,7 | 590,2 / 590,8 | 593,4 / 593,3 | 199,2 / 200,8 |
| DEWMA₃ | 617,6 / 615,2 | 621,2 / 616,8 | 616,9 / 617,5 | 199,0 / 200,2 |
| DCUSUM₃ | 581,2 / 581,6 | 581,9 / 581,7 | 575,0 / 575,7 | 200,2 / 200,5 |

DCUSUM₃ ở Table 2 (intercept), Table 3 (slope) và Table 4 (phương sai), mô phỏng / paper:

| Điểm | ARL | SDRL | MDRL |
| --- | --- | --- | --- |
| δ_I = 0,2 | 45,09 / 45,53 | 27,81 / 28,02 | 40 / 40 |
| δ_I = 1,0 | 3,77 / 3,76 | 1,73 / 1,71 | 3 / 3 |
| δ_S = 0,025 | 77,28 / 76,88 | 58,02 / 57,41 | 63 / 63 |
| δ_S = 0,2 | 3,68 / 3,69 | 1,65 / 1,66 | 3 / 3 |
| δ_E = 1,2 | 31,79 / 31,77 | 28,12 / 28,06 | 24 / 24 |
| δ_E = 2,0 | 3,03 / 3,03 | 2,00 / 2,00 | 3 / 3 |

Số liệu đầy đủ nằm trong `results/`:
- `p1_arl0.csv`, `p1_tables24.csv`, `p1_slope_check.csv`, `p1_slope_naive_fit.csv`, `p1_spot.csv`
- log chạy: `p1_log.txt`, `p1_spot_log.txt`
- `p1_variants.csv` chỉ lưu lượt dò biến thể cuối cùng

### Còn mở ở cuối Giai đoạn 1

1. **Shewhart₃ khi có dịch chuyển lệch 3–7%** (8/12 điểm ngoài dung sai). So với paper, chart này nhạy hơn với dịch I và S nhưng kém nhạy hơn với dịch phương sai. Tính giải tích khớp mô phỏng của tôi, nên lỗi không nằm ở engine. Hai giả thuyết chưa kiểm:
   - paper dùng một giới hạn khác với giới hạn in ở Table 1
   - chart I/S trong paper không bị "nhiễu" khi phương sai tăng

   Vì Shewhart₃ chỉ là đường tham chiếu, điểm này không chặn các giai đoạn sau, nhưng sẽ ghi vào báo cáo cuối.
2. DEWMA₃ ở δ_E = 2,0: mô phỏng 2,21, paper 2,3. Các ô lân cận đều khớp; có thể do paper làm tròn.
3. Giá trị trong paper tự mang sai số Monte Carlo. Ví dụ, ARL₀ tổng của EWMA₃ (200,6) không khớp với ba ARL₀ riêng in trong Table 1 (≈ 584,6, suy ra tổng ≈ 195). Vì vậy dung sai dùng sai số tương đối 2% (hoặc 0,06 tuyệt đối) thay cho |z| ≤ 3.


## Phụ lục B: Giai đoạn 2 — zero-state DCUSUM₃, đủ lưới Table 2–5

**Kết quả: 172/172 điểm đạt cả ARL, SDRL và phân vị** (10⁶ lần lặp mỗi điểm, chạy 95 giây).

| Bảng | Số điểm | Đạt ARL / SDRL / phân vị | Lệch ARL lớn nhất | Lệch ARL trung vị | Phân vị trùng khớp hoàn toàn |
| --- | --- | --- | --- | --- | --- |
| Table 2 (intercept) | 41 | 41 / 41 / 41 | 1,81% (δ_I = 0,10: 105,4 so với 103,5) | 0,26% | 255/287 |
| Table 3 (slope) | 41 | 41 / 41 / 41 | 0,68% (δ_S = 0: 200,2 so với 201,6) | 0,08% | 279/287 |
| Table 4 (phương sai) | 41 | 41 / 41 / 41 | 0,55% | 0,20% | 274/287 |
| Table 5 (đồng thời) | 49 | 49 / 49 / 49 | 1,47% (0,025; 0,025: 152,7 so với 150,5) | 0,41% | 301/343 |

Tổng cộng 1204 giá trị phân vị (MDRL, P05–P95): 92% trùng khớp hoàn toàn, 99% lệch không quá 1 profile. Lệch lớn nhất là 10,9 ở P95 của δ_I = 0 (577 so với 566,1), tức khoảng 2% ở đuôi phân phối.

Nhận xét:
- Một vài điểm lệch vượt xa sai số Monte Carlo của bản tái tạo (SE ≈ 0,09 ở δ_I = 0,10), nhưng vẫn dưới 2%. Cách giải thích hợp lý nhất là số của paper tự mang sai số mô phỏng, hoặc ở một số điểm paper chạy ít lần lặp hơn.
- Ở Table 3, SDRL có sai số tương đối lớn (tới 53%) chỉ ở các điểm SDRL rất nhỏ (0,02–0,05). Sai số tuyệt đối ở đó vẫn dưới 0,06.
- Kết quả xác nhận lại các quy ước #2 và #3: Table 3 dùng dịch độ dốc trên x chưa mã hóa, Table 5 dùng x đã mã hóa.

Tệp kết quả: `results/p2_table2.csv` … `p2_table5.csv` (từng ô: mô phỏng, paper, đạt/không), `p2_summary.csv`, `p2_log.txt`.

Chạy lại: `python -m dcusum3.experiments.p2_zero_state 1e6` (khoảng 2 phút).

## Phụ lục C: Giai đoạn 3 — so sánh zero-state 5 chart (Table 6–7, Figure 3)

**Kết quả:**

| Chart | Đạt ARL | Đạt SDRL | Lệch ARL lớn nhất |
| --- | --- | --- | --- |
| DCUSUM₃ | 33/33 | 33/33 | 2,2% |
| CUSUM₃ | 33/33 | 33/33 | 2,4% (trong dung sai 0,06 tuyệt đối) |
| EWMA₃ | 32/33 | 33/33 | 2,8% |
| DEWMA₃ | 32/33 | 31/33 | 4,4% |
| Shewhart₃ | 11/33 | 14/33 | 9,3% |

EQL, RARL, PCI và RMI tái tạo của bốn chart trừ Shewhart₃ khớp số in trong paper, lệch tối đa 0,07. Ví dụ với DCUSUM₃:
- intercept: EQL 4,08, RARL 1,42, PCI 1,42, RMI 4,16 (paper 4,08 / 1,42 / 1,43 / 4,16)
- phương sai: EQL 17,07, RMI 2,83 (paper 17,07 / 2,77)

**Định nghĩa thước đo, xác định bằng cách áp mọi biến thể lên chính số ARL của Table 6:**

| Thước đo | Cách paper thực sự tính | Ghi chú |
| --- | --- | --- |
| EQL | (1/10)·Σ δ²·ARL(δ) trên 10 mức có dịch (bỏ điểm IC) | Áp cho cả phương sai, với δ = δ_E (không phải δ_E − 1) |
| RARL | Trung bình của 10 tỉ số ARL/ARL_benchmark, bỏ điểm IC | Benchmark là chart có EQL nhỏ nhất (DEWMA₃ ở cả 3 tham số) |
| PCI | EQL/EQL_benchmark | |
| **RMI** | **Tổng** (không phải trung bình) của 10 giá trị (ARL − ARL_min)/ARL_min, bỏ điểm IC | **Mâu thuẫn với Eq. (20)** (có hệ số 1/(d+1)). Bản tổng khớp số in, sai số ≤ 0,18 do Table 6 làm tròn ARL; bản trung bình lệch tới 24 |

Các định nghĩa này được dùng làm quy ước #8 trong `experiments/p3_compare.py`. Số liệu đối chiếu đầy đủ nằm ở `results/p3_metric_variants.csv`.

**Kết luận so sánh, khẳng định bằng mô phỏng độc lập:**

1. **DEWMA₃ là chart tốt nhất ở zero-state** theo EQL cho cả ba tham số. Xếp hạng theo EQL tái tạo:
   - intercept: DEWMA₃ 2,86 < DCUSUM₃ 4,08 < EWMA₃ 4,45 ≈ CUSUM₃ 4,46 < Shewhart₃ 7,41
   - slope: DEWMA₃ 0,08 < EWMA₃ ≈ DCUSUM₃ ≈ CUSUM₃ 0,12 < Shewhart₃ 0,32
   - phương sai: DEWMA₃ 13,87 < **Shewhart₃ 16,38** < DCUSUM₃ 17,07 < CUSUM₃ 18,39 < EWMA₃ 21,03
2. **Ở phương sai, Shewhart₃ tốt hơn DCUSUM₃.** Mô phỏng cho khoảng cách còn rõ hơn số của paper: EQL 16,38 so với 17,07, RMI 1,78 so với 2,83. Như vậy câu trong lời văn rằng DCUSUM₃ có EQL và RMI thấp hơn Shewhart₃ là sai ở tham số phương sai.
3. Ở slope, DCUSUM₃ ngang EWMA₃ và CUSUM₃. Ở intercept, DCUSUM₃ chỉ nhỉnh hơn hai chart này (4,08 so với 4,45).
4. SDRL của DCUSUM₃ thấp nhất ở các dịch nhỏ (ví dụ δ_I = 0,2: 27,8 so với 40,4 của DEWMA₃), đúng như nhận xét ở danh sách review.

**Shewhart₃ (điểm còn mở, đã rõ hơn):** lệch có hệ thống. Bản tái tạo **kém nhạy hơn 4–9%** với dịch I và S, và **nhạy hơn 2–5%** với dịch phương sai. Mô phỏng khớp công thức giải tích, và ở δ_I = 0,2 khớp đúng 150,9. Vì vậy nguyên nhân nằm ở cách paper cài Shewhart₃, không phải ở dung sai. Thử giả thuyết "giới hạn L_S in trong paper (−3,4131) là đúng" thì giải thích được một phần chiều lệch ở phương sai, nhưng lại cho ARL₀ = 220. Chưa tìm được cách cài nào khớp đồng thời.

Hình vẽ lại: `results/p3_figure3.png`, gồm ARL (thang log), EQL và RMI. Đường liền và cột đặc là tái tạo; dấu × và cột gạch là paper.

Tệp kết quả: `results/p3_arl_sdrl.csv`, `p3_summary.csv`, `p3_metric_variants.csv`, `p3_log.txt`.

Chạy lại: `python -m dcusum3.experiments.p3_compare 1e6` (khoảng 2 phút); thêm `--no-sim` để chỉ kiểm định nghĩa thước đo.

## Phụ lục D: Giai đoạn 4 — steady-state CED (Figure 4–7)

Thiết lập:
- 4 chart × 80 ô × 13 giá trị τ (1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50), tổng 4160 điểm
- mỗi điểm 10⁵ lần lặp; các lần lặp báo động trước τ bị loại; chạy 302 giây
- lưới đọc từ hình:
  - Figure 4: 15 mức δ_I
  - Figure 5: 15 mức δ_S
  - Figure 6: 15 mức δ_E
  - Figure 7: 7 × 5 = **35 ô** (không phải 80 như kế hoạch ghi)

**Kết quả: 83/83 điểm đọc bằng mắt trên hình khớp trong 5%**, 74/83 điểm khớp trong 1%. Lệch lớn nhất (4,5%) ở CUSUM₃ khi δ_E = 3. Đó là ô có trục y thô, nên giá trị đọc bằng mắt kém chính xác.

**Hai quy ước mới cho Figure 4–7:**

| # | Quy ước | Bằng chứng |
| --- | --- | --- |
| 9 | **DEWMA₃ trong Figure 4–7 khác DEWMA₃ trong Table 6.** Hình dùng giới hạn **tiệm cận**, hiệu chỉnh lại cho ARL₀ = 200 (L nhân f = 0,98705, tức L_I, L_S, L_E = 2,690 / 2,692 / 1,059). Table 6 dùng giới hạn chính xác theo thời gian | Ở τ = 1, δ_I = 1, hình cho 5,33. Bản tiệm cận cho 5,33; bản của Table 6 cho 2,64. Bản tiệm cận không hiệu chỉnh lại có ARL₀ = 218 và lệch hình khoảng 5% |
| 10 | Figure 7 dùng dịch độ dốc trên x **đã mã hóa**, giống Table 5. Figure 5 dùng x **chưa mã hóa**, giống Table 3 | Ô (0,05; 0,025) ở τ = 1: tái tạo 136,9, hình ≈ 137 |

Hệ quả của quy ước #9: **DEWMA₃ "tốt nhất ở zero-state" (Table 6) chủ yếu nhờ giới hạn chính xác.** Giới hạn này hẹp ở các profile đầu nên tác dụng giống một FIR (headstart). Cùng chart đó với giới hạn tiệm cận, như paper dùng trong hình, chậm gấp đôi ở τ = 1 khi δ_I = 1 (5,33 so với 2,64). Paper so sánh hai phiên bản DEWMA₃ khác nhau mà không nói rõ.

**Chart có CED nhỏ nhất, theo tái tạo:**

| Hình | τ = 1 | τ = 50 |
| --- | --- | --- |
| Figure 4 (intercept, 15 ô) | DCUSUM₃ 12, EWMA₃ 2, DEWMA₃ 1 | DCUSUM₃ 11, CUSUM₃ 3, DEWMA₃ 1 |
| Figure 5 (slope, 15 ô) | DCUSUM₃ 9, EWMA₃ 4, DEWMA₃ 2 | DCUSUM₃ 8, CUSUM₃ 5, DEWMA₃ 2 |
| Figure 6 (phương sai, 15 ô) | **DCUSUM₃ 15** | **DCUSUM₃ 15** |
| Figure 7 (đồng thời, 35 ô) | **DEWMA₃ 24**, DCUSUM₃ 7, EWMA₃ 4 | **DEWMA₃ 20**, DCUSUM₃ 11, CUSUM₃ 4 |

Tính trung bình ở τ = 50, CED của DCUSUM₃ cao hơn chart tốt nhất 2,3% (Figure 4), 3,5% (Figure 5), 0% (Figure 6) và 7,0% (Figure 7). Mức kém nhất là 13,5–14,9%.

**Đối chiếu với các khẳng định của paper:**

| Khẳng định của paper | Kết quả tái tạo |
| --- | --- |
| δ_I = 0,2: DCUSUM₃ có CED nhỏ nhất ở mọi τ | **Đúng** với DEWMA₃ bản hình (ở τ = 1: 45,0 so với 46,3). Nếu dùng DEWMA₃ bản Table 6 thì sai ở τ = 1 (42,5) |
| 0,6 ≤ δ_I ≤ 1,0: CUSUM₃ nhỉnh hơn | **Đúng** ở τ = 50. Ở τ = 1, EWMA₃ thắng tại δ_I = 0,6–0,8 |
| Từ δ_I ≥ 1,2: DCUSUM₃ tốt nhất | **Đúng** (12/12 ô, mọi τ) |
| Từ δ_S ≥ 0,15: DCUSUM₃ tốt nhất | **Sai.** Ở δ_S = 0,15 và 0,175, DCUSUM₃ không thắng ở τ nào. Ở δ_S = 0,2 chỉ thắng khi τ ≤ 3 (ở τ = 50 thua CUSUM₃ 0,5%). Ranh giới đúng là **δ_S ≥ 0,225** |
| Phương sai: DCUSUM₃ tốt nhất ở mọi panel | **Đúng** (15/15 ô, cả τ = 1 và τ = 50) |
| Dịch đồng thời: DCUSUM₃ có độ trễ ngắn nhất trên phần lớn lưới | **Sai.** DCUSUM₃ chỉ thắng 11/35 ô ở τ = 50, đều ở góc dịch nhỏ (δ_I ≤ 0,2 và δ_S ≤ 0,1). DEWMA₃ thắng 20/35 ô. Ở hàng δ_I = 0,5, DCUSUM₃ chậm nhất trong 4 chart |

Hình vẽ lại: `results/p4_figure4.png` … `p4_figure7.png`. Đường là tái tạo, vòng tròn là giá trị đọc từ hình gốc.

Tệp kết quả:
- `results/p4_ced.csv` (4160 điểm)
- `p4_check.csv` (so với hình)
- `p4_winners.csv` (chart thắng và CED từng ô ở τ = 1 và τ = 50)
- `p4_dewma_fig_calib.json` (hệ số f)
- `p4_log.txt`

Chạy lại: `python -m dcusum3.experiments.p4_steady 1e5` (khoảng 5 phút; hệ số f được lưu lại, xóa file json để hiệu chỉnh lại). Thêm `--plot-only` để chỉ vẽ lại hình.

## Phụ lục E: Giai đoạn 5 — ví dụ ứng dụng (Mục 5, Figure 9, ma trận nhầm lẫn)

**Kết luận: kết quả ứng dụng của paper không tái tạo được dưới thiết kế đã mô tả.** Số tín hiệu, độ chính xác và nhất là độ lớn của các đỉnh trên Figure 9 đều quá xa những gì có thể xảy ra với dịch chuyển 0,02.

Thiết lập:
- 125 profile, 5 khối: IC, δ_I = 0,02, δ_S = 0,02, δ_E = 1,002, rồi δ_I = δ_S = 0,02.
- 5 chart chạy liên tục qua các khối; "tín hiệu" là profile có thống kê chuẩn hóa > 1.
- Mỗi cấu hình gồm 4000 bộ dữ liệu độc lập; các xác suất hiếm được ước lượng trên 200 000 bộ.
- Thử 3 quy ước δ_S (x mã hóa / x = 2, 4, 6, 8 / liều x = 0–1,5), có và không reset sau tín hiệu, cùng hệ số phóng đại dịch chuyển s = 1–50.
- `charts.py` có thêm `zstat()` (thống kê chuẩn hóa, đã kiểm trùng 100% với cờ báo động) và `reset()`.

**1. Với đúng thiết kế (s = 1), số tín hiệu chỉ ở mức báo động giả:**

| Chart | Tín hiệu TB khối II (paper) | Khối III | Khối IV | Khối V | AR trung bình |
| --- | --- | --- | --- | --- | --- |
| Shewhart₃ | 0,12 (2) | 0,14 (2) | 0,13 (1) | 0,15 (4) | 0,50 |
| EWMA₃ | 0,18 (3) | 0,31 (2) | 0,19 (2) | 0,37 (3) | 0,50 |
| CUSUM₃ | 0,27 (8) | 0,47 (3) | 0,30 (3) | 0,60 (6) | 0,50–0,51 |
| DEWMA₃ | 0,45 (1) | 0,83 (0) | 0,52 (0) | 0,99 (5) | 0,50–0,51 |
| DCUSUM₃ | 0,37 (11) | 1,06 (4) | 1,46 (4) | 2,17 (6) | 0,51–0,54 |

Ghi chú về bảng:
- Số trong ngoặc là số paper báo cáo.
- Khi không reset, số tín hiệu của DCUSUM₃ tăng dần qua các khối III–V. Đó là một báo động giả kéo dài mang trạng thái sang khối sau, không phải phát hiện.
- Độ chính xác (AR) kỳ vọng ≈ 0,50 ở mọi chart. Paper báo cáo 0,72 cho DCUSUM₃ ở khối II.

**2. Xác suất để dữ liệu mô phỏng cho kết quả như paper:**

| Sự kiện | Xác suất |
| --- | --- |
| Shewhart₃: 0 / ≥ 2 / ≥ 2 / ≥ 1 / ≥ 4 tín hiệu (đúng mẫu của paper) | 0 trên 200 000 bộ (riêng khối V ≥ 4: 2·10⁻⁵) |
| DCUSUM₃: khối II ≥ 11 tín hiệu | 0,7% (không reset); 0 (có reset) |
| DCUSUM₃: đủ cả mẫu 0 / ≥ 11 / ≥ 4 / ≥ 4 / ≥ 6 | 0,1% (không reset); 0 (có reset) |
| Đỉnh khối II đạt mức trên Figure 9 (Shewhart 3,45; CUSUM 11; DCUSUM 19) | 0 ở mọi cấu hình |

Shewhart₃ là phép kiểm quyết định, vì chart này không có bộ nhớ: kết quả không phụ thuộc reset hay việc mang trạng thái qua khối.

**3. Figure 9 hàm ý những quan sát cực đoan không thể có với σ = 1:**
- Đỉnh Shewhart₃ 3,45 lần ngưỡng ở khối II nghĩa là |z(b₀)| ≈ 10,8 độ lệch chuẩn. Xác suất mỗi profile ≈ 4·10⁻²⁷.
- Đỉnh CUSUM₃ ≈ 11 và DCUSUM₃ ≈ 19 xuất hiện rồi biến mất **trong một profile**. Để điều đó xảy ra cần (a) chart được reset sau tín hiệu và (b) một quan sát z ≥ 48 (CUSUM) hoặc ≥ 59 (DCUSUM) độ lệch chuẩn.
- Như vậy các chart trên Figure 9 chuẩn hóa **không nhất quán với nhau**: cùng profile 47 mà Shewhart₃ ứng với 10,8 sd còn CUSUM₃ ứng với ≥ 48 sd.
- Dạng "gai đơn lẻ" là dấu hiệu của các điểm ngoại lai rời rạc, không phải của một dịch chuyển kéo dài.

**4. Không có hệ số phóng đại s nào tái tạo được đồng thời số tín hiệu và độ lớn đỉnh:**
- Không reset: cần s ≈ 20–25 để DCUSUM₃ có khoảng 11 tín hiệu ở khối II. Khi đó đỉnh trung vị chỉ 1,5 (paper 19), và Shewhart₃ chỉ có 0,3 tín hiệu (paper 2).
- Có reset: kể cả s = 50 (δ = 1,0), DCUSUM₃ chỉ có khoảng 6,4 tín hiệu và đỉnh khoảng 1,6.
- Muốn đỉnh Shewhart₃ đạt 3,45, dịch chuyển phải cỡ 8–10 sd của b₀. Khi đó Shewhart₃ sẽ báo động gần như mọi profile chứ không chỉ 2/25.

**Đề xuất cho review:** yêu cầu tác giả công bố dữ liệu 125 profile (hoặc seed và code sinh dữ liệu), nói rõ đơn vị của δ và σ trong Mục 5, cho biết chart có reset sau tín hiệu hay không, và cách chuẩn hóa trục y của Figure 9. Nếu không có những thông tin này, bảng phát hiện, ma trận nhầm lẫn và độ chính xác 0,72 không thể dùng làm bằng chứng cho DCUSUM₃.

Tệp kết quả:
- `results/p5_design_s1.csv` (6 cấu hình × 5 chart: trung bình, xác suất, đỉnh)
- `results/p5_scale_scan.csv` (quét s)
- `results/p5_log.txt`

Chạy lại: `python -m dcusum3.experiments.p5_application 4000` (khoảng 2 giây).

## Phụ lục F: dựng ngược dữ liệu Mục 5 từ Figure 9

**Câu hỏi:** không có dữ liệu hay seed của tác giả, có tìm được một bộ dữ liệu tái tạo Figure 9, bảng phát hiện và ma trận nhầm lẫn không?
**Trả lời:** không có bộ dữ liệu *chung* nào làm được. Nhưng Figure 9 tách gọn thành **hai bộ dữ liệu khác nhau**, mỗi bộ khớp một nhóm chart. Điều đó cho thấy 5 chart trong Mục 5 không được so sánh trên cùng dữ liệu.

### F.1 Số hóa Figure 9 (`experiments/p6_digitize_fig9.py` → `targets/fig9_digitized.csv`)

Cách làm:
- Nhận dạng chấm xanh/đỏ theo màu.
- Trục y hiệu chỉnh bằng tâm các nhãn số; riêng panel (e) dùng nhãn 20,0 và đường ngưỡng = 1.
- Trục x là lưới đều x = a + b·t, khớp từ tâm các chấm rời (sai số khoảng 0,4 px) và neo bằng các đường chấm ngăn khối.
- Vì các chấm chồng lên nhau (rộng khoảng 15 px, cách nhau khoảng 5,9 px), giá trị mỗi chấm được tách bằng phương pháp "vẽ lại và so sánh" với elip mẫu. Chữ đè lên chấm được coi là vùng không xác định.

**Kiểm chứng:**
- Số tín hiệu theo khối khớp bảng phát hiện của paper ở **25/25 ô**.
- Profile phát hiện đầu tiên khớp **25/25 ô**.
- Vậy Figure 9 và bảng phát hiện nhất quán với nhau, và bản số hóa đủ tin cậy. Ảnh chồng để kiểm tra bằng mắt nằm ở `results/p6_fig9_overlay_*.png`.

### F.2 Kiểm tra cận, không phụ thuộc mô hình (`results/p6_bound_test.csv`)

Shewhart₃ không có bộ nhớ, nên giá trị của nó tại profile t chặn trên độ lệch của dữ liệu tại t: |zI|, |zS| ≤ 3,41·Z_Shewhart (đã lấy cận rộng nhất, kể cả giới hạn in sai), eE ≤ 1,45·Z_Shewhart. Một CUSUM chỉ tăng được tối đa (x − k)/h mỗi bước. Từ đó có mức tối đa mà mỗi chart nhớ có thể đạt tại t. Phép kiểm này đúng bất kể chart có reset hay không, và đã cộng thêm biên 3σ cho sai số số hóa.

| Chart | Số profile vượt mức tối đa có thể | Ví dụ |
| --- | --- | --- |
| EWMA₃ | 1 (nhẹ: 0,8 so với 0,6) | — |
| CUSUM₃ | **13** | #31: 4,6 so với tối đa 0,5; #49: 9,1 so với 0,8; #73: 6,8 so với 1,3 |
| DCUSUM₃ | **14** | #31: 7,4 so với 0,7; #47: 19,1 so với 8,2; #49: 15,4 so với 1,0; #91: 8,6 so với 0,8 |

Thêm vào đó, nếu không reset thì CUSUM₃ và DCUSUM₃ còn rơi xuống dưới mức tối thiểu có thể ở 10–12 profile (ví dụ #48: 0,6 trong khi phải ≥ 16,3), nghĩa là chart phải đã được reset sau tín hiệu.

### F.3 Dựng ngược bằng tối ưu (`experiments/p6_inverse.py`)

Thuật toán:
- Ẩn số là (zI, zS, eE) của 125 profile, tổng 375 ẩn; dữ liệu là 625 giá trị số hóa.
- Beam search giữ 16 nhánh qua từng profile, rồi tinh chỉnh toàn cục bằng Levenberg–Marquardt (Jacobian tính theo lô).
- Hàm mất mát có trọng số theo sai số số hóa của từng panel, cộng một prior N(0,1) yếu.
- Tự kiểm tra trên dữ liệu tổng hợp có đáp án: tín hiệu dựng lại trùng 98–99,7%, Z khớp với trung vị 0,4–0,6σ.
- Giới hạn cơ bản: **không tách được độ lệch hệ số chặn khỏi độ lệch độ dốc**, vì mọi chart dùng giới hạn gần như bằng nhau cho I và S. Vì vậy dưới đây dùng max(|zI|, |zS|).

| Dựng ngược với | RMS phần dư (σ số hóa) | Profile khớp kém (> 5σ) | Số ô tín hiệu khớp bảng |
| --- | --- | --- | --- |
| Cả 5 chart, không reset | 20,1 | 53 | 9/25 |
| Cả 5 chart, có reset | 22,2 | 67 | 8/25 |
| Cả 5 chart, có reset, DEWMA₃ bản hình | 22,1 | 50 | 7/25 |
| **Bộ A: chỉ Shewhart₃ + EWMA₃ + DEWMA₃** | **2,5** | 16 | Shewhart₃, EWMA₃ khớp 10/10; DEWMA₃ 2/5 (các chấm 1,02–1,12 sát ngưỡng) |
| **Bộ B: chỉ CUSUM₃ + DCUSUM₃, có reset** | **1,0** | **0** | CUSUM₃ 5/5; DCUSUM₃ 2/5 (lệch 1 tín hiệu ở 3 khối, các chấm sát ngưỡng) |
| Bộ B, không reset | 3,7 | 17 | — |

Hình: `results/p6_two_datasets.png` (hai bộ dữ liệu và các panel tương ứng) và `results/p6_reconstruction.png` (một bộ chung, không khớp).

### F.4 Các đỉnh CUSUM₃/DCUSUM₃ là cú tăng phương sai (`results/p6_spike_ratio.csv`)

Khi chart nhảy từ gần 0, tỉ số giữa đỉnh DCUSUM₃ và đỉnh CUSUM₃ cho biết nguồn gốc cú nhảy. Nếu nguồn gốc là vị trí, tỉ số khoảng 1,41; nếu là phương sai (h_E nhỏ), khoảng 1,73–1,79. Giả thuyết phương sai dự báo đỉnh DCUSUM₃ gần như chính xác:

| Profile | CUSUM₃ | DCUSUM₃ (hình) | Dự báo nếu là phương sai | Dự báo nếu là vị trí | MSE gấp | Shewhart₃ tại đó | Shewhart_E phải là (nếu cùng dữ liệu) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31 | 4,56 | 7,42 | 7,46 | 6,37 | 582 | 0,33 | 3,43 |
| 47 | 11,17 | 19,13 | 19,28 | 15,78 | 1,9·10⁶ | 3,44 | 7,79 |
| 49 | 9,08 | 15,37 | 15,53 | 12,80 | 1,4·10⁵ | 0,38 | 6,41 |
| 73 | 6,79 | 11,40 | 11,43 | 9,54 | 8 794 | 0,94 | 4,90 |
| 91 | 5,25 | 8,62 | 8,68 | 7,35 | 1 346 | 0,32 | 3,89 |

Nếu cùng dữ liệu, Shewhart₃ phải báo động mạnh (3,4–7,8 lần ngưỡng) ở chính các profile này, nhưng trên hình nó chỉ ở mức 0,3–0,9. Ngoài ra, các cú tăng phương sai lại nằm chủ yếu ở khối II (dịch hệ số chặn), không phải khối IV (dịch phương sai).

### F.5 Kết luận

1. Bảng phát hiện và ma trận nhầm lẫn **tái tạo được**, nhưng chỉ khi dùng hai bộ dữ liệu: bộ A cho Shewhart₃, EWMA₃, DEWMA₃ và bộ B (có reset) cho CUSUM₃, DCUSUM₃. Khi đó các chart không được so trên cùng dữ liệu, nên kết luận "DCUSUM₃ phát hiện nhiều và sớm nhất" ở Mục 5 không có giá trị so sánh.
2. Cả hai bộ đều không giống thiết kế đã mô tả (dịch 0,02σ). Bộ A có vài điểm lệch 4–6 sd hoặc MSE tăng cỡ 600 lần. Bộ B có những cú tăng phương sai đến 1,9·10⁶ lần.
3. Giải thích khả dĩ nhất: chart phương sai của CUSUM₃/DCUSUM₃ trong ứng dụng bị cài sai (ví dụ dùng MSE thay vì ln MSE, hoặc sai thang chuẩn hóa), hoặc hai nhóm chart chạy trên hai bộ dữ liệu sinh khác nhau. Đây là câu hỏi cụ thể cần gửi tác giả.

Chạy lại:
```
python -m dcusum3.experiments.p6_digitize_fig9
python -m dcusum3.experiments.p6_inverse selftest           # tự kiểm tra, khoảng 5 phút
python -m dcusum3.experiments.p6_inverse khong_reset reset reset_dewma_hinh nhom_SED nhom_CU_reset nhom_CU_khong_reset   # khoảng 18 phút
python -m dcusum3.experiments.p6_analyze
```

## Phụ lục G: thử các cơ chế sinh dữ liệu thay thế (`experiments/p6_hypotheses.py`)

**Câu hỏi:** có cơ chế sinh dữ liệu hợp lý nào (khác thiết kế đã mô tả) khiến kết quả Mục 5 của paper trở thành kết quả "bình thường" không?
**Trả lời:** không. Trong 45 cấu hình × 2 chế độ reset, mỗi cấu hình 20 000 bộ dữ liệu, **không cấu hình nào tái tạo được cả 5 chart cùng lúc**, kể cả với tiêu chí nới lỏng (tỉ lệ < 1/20 000). Hai nhóm chart chỉ khớp được một phần, và mỗi nhóm cần một cơ chế khác nhau. Kết quả này nhất quán với phụ lục F.

### G.1 Cách làm

- Dữ liệu được sinh ở mức quan sát Y, nên một điểm đo ngoại lai tác động đồng thời lên b₀, b₁ và MSE như thực tế. Dưới H0, bộ sinh này khớp kết quả Giai đoạn 5.
- Giả thuyết thử:

| Mã | Giả thuyết | Tham số |
| --- | --- | --- |
| H0 | Thiết kế gốc (δ = 0,02; δE = 1,002) | — |
| H0′ | Phóng đại dịch chuyển | s = 10, 20 |
| H1 | Dịch **2% tương đối**: B₀ 13 → 13,26, B₁ 2 → 2,04 | δS trên x mã hóa / chưa mã hóa; δE = 1,002 / 1,02 |
| H2 | σ dữ liệu lớn hơn σ₀ của giới hạn | r = 1,2; 1,5 |
| H3 | Ngoại lai từng điểm đo: Y += ±kσ với xác suất ε | ε ∈ {0,5; 1; 2; 5}%, k ∈ {5, 10, 20, 40} |
| H4 | Sai số Student-t | ν = 2,5; 3; 5 |
| H1+H3, H1+H4 | Kết hợp | — |
| H5 | Ở khối II–V, thỉnh thoảng một profile có σ nhân m (gợi ý từ phụ lục F) | xác suất 8% hoặc 15%; m = 10, 100, 1000 |

- **Thống kê so sánh**, cho mỗi chart: số tín hiệu theo khối (bảng phát hiện) và đỉnh theo khối (Figure 9 đã số hóa).
- **Thước đo:**
  - *Tỉ lệ khớp*, kiểu ABC rejection. Chặt: khối I đúng bằng paper, các khối II–V lệch ≤ 1 tín hiệu. Nới lỏng: khối I đúng bằng paper, tổng khối II–V lệch ≤ 2.
  - p-value Monte Carlo của khoảng cách chuẩn hóa. Thước đo này **không dùng để kết luận**: các mô hình rất phân tán (ngoại lai mạnh) cho p cao chỉ vì mọi kết quả đều "có thể xảy ra".

### G.2 Kết quả

| Tiêu chí | Nhóm A (Shewhart₃/EWMA₃/DEWMA₃) | Nhóm B (CUSUM₃/DCUSUM₃) | **Cả 5 chart** |
| --- | --- | --- | --- |
| Tỉ lệ khớp chặt, tốt nhất | ≤ 0,01% | 0 | **0** |
| Tỉ lệ khớp nới lỏng, tốt nhất | 1,6% (H5: 8%, σ×10, *có reset*) | 1,5% (H1: 2% tương đối, *không reset*) | **0 (< 1/20 000) ở mọi cấu hình** |
| Đỉnh khớp Figure 9 (trong ×1,5) | Không cấu hình nào | Không cấu hình nào | Không |

Vì sao từng họ giả thuyết thất bại (giá trị trung bình mô phỏng so với paper):

| Đặc điểm của paper | Dịch chuyển (H0, H1) | Ngoại lai / đuôi dày (H3, H4) | Tăng phương sai rời rạc (H5) |
| --- | --- | --- | --- |
| Khối I gần như không có tín hiệu, các khối sau có nhiều | Có | **Không**: CUSUM₃ có 7–8 tín hiệu ở khối I (paper 0) | Có |
| CUSUM₃ khoảng 8, DCUSUM₃ khoảng 11 tín hiệu ở khối II | H1 chỉ 2,7 và 3,3 | Có nếu không reset, nhưng ở mọi khối | Không reset: 12–19, có reset: 2–4 |
| Đỉnh CUSUM₃ khoảng 11, DCUSUM₃ khoảng 19 | **Không** (1–2,5) | **Không** (3–4,6) | m = 10 thì quá thấp (4–6); m ≥ 100 thì quá cao (30–1800) |
| Shewhart₃ chỉ có 2 tín hiệu và đỉnh 3,4 ở khối II | Không (0,2 và 0,9) | Phân bố đều mọi khối | Đúng số tín hiệu nhưng Shewhart₃ *cũng* lên 4–530 lần ngưỡng, và CUSUM₃ khi có reset chỉ 2 tín hiệu (paper 8) |

### G.3 Kết luận

1. Không có cơ chế sinh dữ liệu đơn lẻ, hợp lý nào làm kết quả Mục 5 trở thành kết quả bình thường. Với cả 5 chart cùng lúc, mọi cấu hình đều có tỉ lệ khớp bằng 0.
2. Nhóm A và nhóm B chỉ khớp được một phần, dưới hai cơ chế khác nhau và hai chế độ reset trái ngược nhau. Điều này độc lập xác nhận phát hiện ở phụ lục F: các chart trong Mục 5 không được chạy trên cùng một dữ liệu với cùng một cách cài đặt.
3. Dịch 2% tương đối (H1), cách hiểu tự nhiên nhất cho bài toán bám cặn, giải thích được *số lượng* tín hiệu của CUSUM₃/DCUSUM₃ ở mức thô, nhưng không giải thích được độ lớn đỉnh lẫn mẫu tín hiệu của Shewhart₃/EWMA₃/DEWMA₃.

Tệp kết quả: `results/p6_hypotheses.csv` (tỉ lệ khớp, p-value, trung bình mô phỏng cho mọi cấu hình) và `results/p6_hypotheses_log.txt`.
Chạy lại: `python -m dcusum3.experiments.p6_hypotheses 20000` (khoảng 1–2 phút).

## Phụ lục H: làm lại thí nghiệm ứng dụng một cách công bằng (`experiments/p7_fair.py`)

**Câu hỏi:** bỏ qua số liệu cụ thể của paper, khẳng định "DCUSUM₃ phát hiện nhiều và sớm nhất" ở Mục 5 có đúng về mặt thống kê không, nếu thí nghiệm được làm đúng?
**Trả lời:** **chỉ đúng khi các chart chạy liên tục qua các khối như paper**, và lý do là các chart có bộ nhớ dài giữ báo động từ khối trước, chứ không phải phát hiện sớm hơn. Khi loại bỏ hiệu ứng này, DCUSUM₃ không còn dẫn đầu, trừ với dịch phương sai.

### H.1 Thiết kế

- Giữ cấu trúc của paper: 125 profile, 5 khối × 25 (I: IC; II: δI; III: δS; IV: δE; V: δI + δS). Dữ liệu sinh ở mức điểm đo Y; δS áp trên x chưa mã hóa như Table 3. 5000 bộ dữ liệu cho mỗi kịch bản.
- Bốn kịch bản dịch chuyển phát hiện được (chọn theo ARL của DCUSUM₃ ở Table 2–4):

| Kịch bản | δI | δS | δE |
| --- | --- | --- | --- |
| Nhỏ (ARL ≈ 45) | 0,2 | 0,04 | 1,15 |
| Vừa (ARL ≈ 18) | 0,4 | 0,075 | 1,3 |
| Lớn (ARL ≈ 6) | 0,75 | 0,15 | 1,6 |
| 2% tương đối | 0,26 | 0,04 | 1,02 |

- Ba chế độ chạy:
  - **liên tục**: như paper, không reset, trạng thái mang sang khối sau
  - **reset**: đặt chart về 0 sau mỗi tín hiệu
  - **mỗi khối**: khởi động lại chart ở đầu mỗi khối; đây là so sánh sạch nhất
- 6 chart: 5 chart của paper, cộng DEWMA₃ bản giới hạn tiệm cận (bản dùng trong Figure 4–7), vì bản Table 6 có lợi thế giống headstart khi khởi động lại.
- Thước đo: độ trễ đến tín hiệu đầu tiên trong khối (không phát hiện tính là 26), số tín hiệu, xác suất phát hiện sớm nhất. Vì các chart chạy trên **cùng dữ liệu**, có thể so sánh cặp DCUSUM₃ với đối thủ nhanh nhất, kèm khoảng tin cậy 95% bằng bootstrap.

### H.2 Kết quả

**Hiệu ứng mang sang** (xác suất có tín hiệu ngay ở profile đầu của khối III–V, trung bình mọi kịch bản):

| Chart | Liên tục | Reset | Mỗi khối |
| --- | --- | --- | --- |
| Shewhart₃ (không bộ nhớ, mức nền) | 0,073 | 0,073 | 0,073 |
| EWMA₃ | 0,230 | 0,054 | 0,002 |
| CUSUM₃ | 0,438 | 0,058 | 0,009 |
| DEWMA₃ (Table 6 / tiệm cận) | 0,434 / 0,442 | 0,044 / 0,045 | 0,149 / 0,000 |
| **DCUSUM₃** | **0,707** | 0,069 | 0,024 |

Khi chạy liên tục, 71% số lần DCUSUM₃ đã ở trên ngưỡng ngay khi khối mới bắt đầu.

**Độ trễ trung bình**, kịch bản vừa (đơn vị profile):

| Chế độ | Khối | Shewhart₃ | EWMA₃ | CUSUM₃ | DEWMA₃ (T6) | DEWMA₃ (tiệm cận) | DCUSUM₃ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Liên tục | II (δI) | 22,2 | 13,9 | 13,9 | 13,4 | **13,1** | 15,0 |
| Liên tục | IV (δE) | 14,2 | 11,9 | 3,6 | 5,9 | 5,6 | **1,0** |
| Reset | II (δI) | 22,2 | 14,0 | 14,0 | 13,5 | **13,3** | 15,2 |
| Reset | IV (δE) | 14,2 | 13,9 | 13,8 | 15,1 | 14,7 | **12,8** |
| Mỗi khối | II (δI) | 22,2 | 14,4 | 14,7 | **11,3** | 14,0 | 16,6 |
| Mỗi khối | IV (δE) | 14,2 | 15,5 | 15,0 | **11,7** | 17,4 | 14,5 |

Độ trễ 1,0 của DCUSUM₃ ở khối IV khi chạy liên tục là báo động còn sót lại, không phải phát hiện: khi reset, con số này thành 12,8.

**Số ô** (4 kịch bản × 4 khối = 16 ô mỗi chế độ) **mà DCUSUM₃ có độ trễ nhỏ nhất:**

| Đối thủ dùng | Liên tục | Reset | Mỗi khối |
| --- | --- | --- | --- |
| DEWMA₃ bản Table 6 | 10/16 | 7/16 | **0/16** (DEWMA₃ thắng 16/16) |
| DEWMA₃ bản tiệm cận | 10/16 | 7/16 | **1/16** (DEWMA₃ 8, Shewhart₃ 4, EWMA₃ 3) |

**So sánh cặp với đối thủ nhanh nhất** (`results/p7_fair_pairs.csv`):
- **Khối II (dịch hệ số chặn):** DCUSUM₃ *chậm hơn* ở mọi kịch bản và mọi chế độ, từ 0,6 đến 5,4 profile; khoảng tin cậy 95% không chứa 0.
- **Khối IV (dịch phương sai), chế độ reset:** DCUSUM₃ *nhanh hơn* ở 4/4 kịch bản (0,2–0,9 profile). Điều này khớp với Figure 6 (steady-state).
- **Chế độ mỗi khối:** DCUSUM₃ chậm hơn đối thủ tốt nhất ở 15/16 ô (0,25–5,6 profile).

Số báo động giả trung bình ở khối I tương đương nhau (Shewhart₃ 0,12; DCUSUM₃ 0,12; CUSUM₃ 0,18; DEWMA₃ 0,23–0,39), nên chênh lệch trên không đến từ việc chart này dễ báo động hơn chart kia.

### H.3 Kết luận

1. **Thiết kế chạy liên tục của Mục 5 có lợi cho các chart có bộ nhớ dài.** Một báo động ở khối II được tính tiếp thành "phát hiện" ở khối III–V. Số tín hiệu và độ chính xác (AR) trong thiết kế này vì thế phản ánh *độ dai dẳng* của báo động nhiều hơn là tốc độ phát hiện.
2. **Khi loại bỏ hiệu ứng mang sang** (khởi động lại ở mỗi khối), DCUSUM₃ không dẫn đầu ở 15/16 ô. Với cách so sánh này, khẳng định "DCUSUM₃ phát hiện nhiều và sớm nhất" **không được ủng hộ**.
3. Ưu điểm có thật của DCUSUM₃ là **dịch phương sai**: nhanh nhất ở khối IV khi reset sau tín hiệu, nhất quán với Figure 6. Với dịch hệ số chặn, DCUSUM₃ luôn chậm hơn DEWMA₃ hoặc CUSUM₃.
4. **Đề xuất cho paper:** đánh giá ứng dụng bằng nhiều lần lặp, khởi động lại chart (hoặc reset sau tín hiệu) giữa các kịch bản, và báo cáo độ trễ phát hiện kèm khoảng tin cậy thay cho AR.

Tệp kết quả: `results/p7_fair.csv` (mọi chart × khối × kịch bản × chế độ), `results/p7_fair_pairs.csv` (so sánh cặp có khoảng tin cậy), `results/p7_log.txt`.
Chạy lại: `python -m dcusum3.experiments.p7_fair 5000` (vài giây).

