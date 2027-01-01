# Suy luận ngôn ngữ tự nhiên tiếng Việt: GRIP và SAHLM

Mã nguồn khóa luận. Hai phương pháp dùng chung một thư viện thí nghiệm:

- **GRIP** (`src/vnli/grip`): lớp đọc biểu diễn theo vai trò tiền đề/giả thuyết trên CafeBERT.
- **SAHLM** (`src/vnli/sahlm`): kết hợp bộ mã hóa với bộ giải mã QLoRA.
- **lib** (`src/vnli/lib`): dữ liệu, huấn luyện, đánh giá, độ trễ, W&B, Hugging Face, Colab và Modal.

## Bắt đầu

```bash
make install
make test
cp .env.example .env      # điền HF_TOKEN, WANDB_API_KEY
.venv/bin/vnli --help
```

## Chạy trên Google Colab

**Bằng notebook:** chạy `vnli pack`, tải `dist/vietnamese-nli.zip` lên `/content`, mở một notebook
trong `notebooks/` và chạy lần lượt. Chọn L4, A100 hoặc H100; T4 không hỗ trợ BF16.

**Bằng Colab CLI** (tự nén, tải lên, chạy, lấy báo cáo rồi tắt máy):

```bash
vnli submit --runtime colab --gpu A100 --config configs/grip/main.yaml --dataset vinli --seed 42
```

## Chạy trên Modal H200

```bash
modal secret create vietnamese-nli HF_TOKEN=... WANDB_API_KEY=...      # một lần
vnli submit --runtime modal_h200 --config configs/sahlm/main.yaml --dataset vinli --seed 42
vnli fetch      # lấy mọi kết quả về máy, không kèm checkpoint
```

Mỗi run dùng một máy riêng, tối đa 3 máy cùng lúc (`configs/runtime/modal_h200.yaml`).
Trước khi chạy thật, thêm `--preflight` để diễn tập toàn bộ trên đúng GPU đó.
Thêm `--dry-run` để xem danh sách run, hoặc `--smoke` để thử 48 mẫu trước khi trả tiền chạy thật.

## Lệnh

| Lệnh | Việc |
|---|---|
| `doctor` | kiểm tra GPU, BF16, ổ đĩa, thư viện, khóa truy cập |
| `preflight` | diễn tập trọn vòng đời một run trên 48 mẫu: train, bị ngắt, chạy tiếp, lưu, tải lại, phân tích |
| `train` / `matrix` | chạy một run / cấu hình × dữ liệu × seed |
| `evaluate`, `benchmark`, `analyze` | đánh giá lại, đo độ trễ, phân tích lỗi hoặc cổng |
| `prompt` | đánh giá LLM qua API (tốn phí) |
| `fetch` | lấy kết quả từ Modal về máy |
| `pull` | tải run đã lưu trên Hugging Face |
| `report` | bảng Markdown/LaTeX và ma trận nhầm lẫn |
| `pack`, `submit` | nén mã nguồn, gửi việc lên Colab/Modal |

Chi tiết: [kiến trúc](docs/architecture.md), [tái lập](docs/reproduce.md),
[đối chiếu khóa luận với mã](docs/paper_to_code.md).
