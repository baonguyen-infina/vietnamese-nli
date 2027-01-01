# Kiến trúc

```text
cli  ->  grip, sahlm  ->  lib
```

`grip` và `sahlm` không import nhau; `lib` không import phương pháp nào. Mỗi phương pháp đăng ký một
lớp `BaseMethod` với `MethodRegistry`. `tests/contract` kiểm tra các quy tắc này.

| Thành phần | Mẫu thiết kế | Cách mở rộng |
|---|---|---|
| `BaseMethod` | Abstract Factory | thêm phương pháp mới |
| `BaseReadout`, `BaseFusion`, `BasePooler` | Strategy + Registry | thêm lớp, đăng ký tên, viết YAML |
| `BaseNLIDataset`, `BaseTrainer` | Template Method | thêm dữ liệu hoặc thay bước huấn luyện |
| `Callback` (EMA, dừng sớm, W&B) | Observer | thêm hành vi khi huấn luyện |
| `BaseRuntime` (Local, Colab, Modal) | Strategy | thêm nơi chạy |
| `ExperimentRunner` | Facade | điểm vào duy nhất của mọi lệnh |

## Một run

1. Tải dữ liệu từ revision cố định, kiểm tra số mẫu và nhãn.
2. Huấn luyện, chọn checkpoint chỉ theo Macro-F1 trên dev.
3. Nạp lại checkpoint, đánh giá test một lần.
4. Ghi kết quả vào `outputs/runs/<run_id>/` và tải lên Hugging Face.

| Tệp | Nội dung |
|---|---|
| `manifest.json` | cấu hình, hash dữ liệu và mã nguồn, phiên bản thư viện |
| `best.pt` | trọng số được huấn luyện (bộ giải mã 4-bit gốc được tải lại từ Hub) |
| `resume.pt` | trạng thái để chạy tiếp; xóa khi xong |
| `result.json` | điểm dev/test từng nhãn, ma trận nhầm lẫn, số tham số, thời gian train, VRAM |
| `train_history.csv`, `dev_history.csv` | đường loss, tốc độ học, điểm dev theo bước |
| `dev_predictions.csv`, `test_predictions.csv` | nhãn đúng, nhãn đoán, xác suất và logit từng câu |
| `dev_samples.csv`, `test_samples.csv` | như trên, kèm nguyên văn câu (không đưa lên repo public) |
| `dev_representations.npz`, `test_representations.npz` | vector cặp câu, cổng, trọng số chú ý (vẽ t-SNE, heatmap) |
| `latency.json` | ms/mẫu (3 lần đo) ở batch chuẩn và batch 1, GPU, VRAM khi suy luận |
| `analysis_errors.json`, `analysis_gate.json` | lỗi theo cặp nhãn kèm id câu; can thiệp cổng (GRIP) |

Thứ tự nhãn ở mọi nơi là `entailment, contradiction, neutral` (`LabelSchema`).
