# Đối chiếu khóa luận với mã

| Khái niệm | Mã |
|---|---|
| Mặt nạ tiền đề/giả thuyết | `grip/pooling.py: RoleMasks` |
| Gộp chú ý theo vai trò | `grip/pooling.py: RoleAttentivePooler` |
| `[u; v; u*v; abs(u-v)]` và nút cổ chai | `grip/relation.py` |
| Cổng phần dư | `grip/fusion.py: GatedResidualFusion` |
| CLS-MLP, TAP-CLS | `grip/readouts.py` |
| MSD / EMA | `grip/heads.py` / `lib/training/callbacks/ema.py` |
| Can thiệp cổng | `grip/analysis.py` |
| Nhánh mã hóa và nhánh QLoRA | `sahlm/branches.py` |
| Bảy cơ chế kết hợp | `sahlm/fusion/` |
| Câu nhắc | `sahlm/prompts/templates.py` |

## Ba cơ chế kết hợp đã sửa

Trong mã cũ, cross-attention, grouped-query attention và flash attention chỉ có một khóa (vector bộ
giải mã). Softmax trên một phần tử luôn bằng 1, nên đầu ra không phụ thuộc bộ mã hóa.

Bản này dùng `q = e`, `K = V = [e; d]`, cộng phần dư từ `e`. Vì vậy số tham số, độ trễ và điểm của ba
cơ chế này khác bản cũ và phải chạy lại. Flash attention là cùng hàm toán học với cross-attention,
chỉ khác nhân tính toán; nhân flash cần FP16/BF16, còn đánh giá FP32 dùng nhân dự phòng.

## Khác biệt nhỏ

- Bộ giải mã không tính logits từ vựng, vì mô hình chỉ dùng trạng thái ẩn.
- Câu nhắc Llama có một BOS; mã cũ thêm BOS hai lần.
