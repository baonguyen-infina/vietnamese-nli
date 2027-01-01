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

## Cơ chế kết hợp dùng chú ý chéo

Cross-attention, grouped-query attention và flash attention dùng `q = e`, `K = V = [e; d]`, cộng phần dư
từ `e`. Flash attention là cùng hàm toán học với cross-attention, chỉ khác nhân tính toán; nhân flash cần
FP16/BF16, còn đánh giá FP32 dùng nhân dự phòng.

## Ghi chú cài đặt

- Bộ giải mã không tính logits từ vựng, vì mô hình chỉ dùng trạng thái ẩn.
- Câu nhắc Llama có đúng một BOS.
