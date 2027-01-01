# Tái lập kết quả

| Nhóm thí nghiệm | Cấu hình |
|---|---|
| GRIP và các lớp đọc | `configs/grip/main.yaml configs/grip/readouts` |
| Cắt bỏ thành phần GRIP | `configs/grip/ablations` |
| Công thức huấn luyện | `configs/grip/recipes` |
| SAHLM và cặp mô hình nền | `configs/sahlm/main.yaml configs/sahlm/backbones` |
| Cơ chế kết hợp | `configs/sahlm/main.yaml configs/sahlm/fusions` |
| Mô hình đơn nhánh | `configs/sahlm/baselines` |
| LLM dùng câu nhắc | `configs/sahlm/prompting` (lệnh `prompt`) |

```bash
vnli matrix --config configs/grip/main.yaml configs/grip/readouts
vnli report --method grip --format latex
```

Mặc định là 3 bộ dữ liệu và seed 42, 2024, 3407. Run bị ngắt sẽ chạy tiếp từ `resume.pt` nếu thư mục
`outputs` còn. Trên Colab, thư mục này mất khi máy bị thu hồi; đặt `VNLI_OUTPUT_DIR` vào Google Drive
nếu cần chạy tiếp giữa chừng (`resume.pt` của GRIP khoảng 9 GB, và cần gấp đôi khi ghi). Run đã xong được tự lấy
lại từ Hugging Face. Modal giữ mọi thứ trong volume.

Checkpoint trên Hugging Face để public (`storage.private: false`). Mọi kết quả đều được tải lên, trừ
`*_samples.csv` vì file này trích nguyên văn câu trong dữ liệu. Ghép `id` trong `*_predictions.csv` với bộ dữ
liệu gốc là có lại đủ nội dung.

## Kiểm thử

```bash
pytest                 # CPU, không cần mạng, dùng mô hình rất nhỏ
pytest -m network      # dữ liệu và tokenizer thật
pytest -m gpu          # mô hình thật, cần GPU CUDA
VNLI_GRIP_REPO=... VNLI_SAHLM_REPO=... pytest tests/parity    # so với hai kho mã gốc
```

## Lưu ý khi so số

- Dùng cùng loại GPU khi so độ trễ. `benchmark` bỏ các batch khởi động, chạy 3 lần và lấy trung vị.
- Dữ liệu dùng nguyên bản phát hành. Kho GRIP cũ bỏ 2 mẫu train ViANLI và 15 mẫu train ViMedNLI.
- Tên model trong `configs/sahlm/prompting` phụ thuộc nhà cung cấp API; kiểm tra trước khi chạy.
