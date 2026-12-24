# CS222 · E2Rank

Chạy lại phần đánh giá [E2Rank-0.6B](https://github.com/Alibaba-NLP/E2Rank) trong seminar, so sánh [RankQwen3](https://github.com/liuqi6777/llm4ranking) và thử nghiệm Search-R1. Xem kết quả đã lưu bằng `python3 report.py --reference` và [bảng phân tích](reference/breakdown.txt).

## Cài đặt

Linux, Python 3.12, Git và GPU NVIDIA hỗ trợ BF16. Máy thử nghiệm dùng RTX 3060 12 GB.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh setup   # tải code, model, dữ liệu và chuẩn bị BM25 tiếng Việt
```

## Chạy lại

```bash
bash run.sh bm25    # BM25 → E2Rank
bash run.sh dense   # E2Rank Dense và Self-rerank
bash run.sh rank    # BM25 và BM25 → RankQwen3, tự tiếp tục khi chạy lại
python report.py    # nDCG@10 và giây/query
python breakdown.py # theo hop trên VixSTORY và ViHERMES
```

5.652 query trên DL19, SciFact, VieQuADRetrieval, VixSTORY và ViHERMES. DL19 chỉ dùng ứng viên BM25. E2Rank dùng 20 tài liệu trong prompt để xếp lại top 100. RankQwen3 chạy từng query, cửa sổ 20, bước 10.

```bash
bash run.sh agent         # Search-R1-3B với E5, E2Rank Dense và Self
python breakdown.py agent # EM, F1, evidence và McNemar
bash run.sh mmr           # tùy chọn, pilot VixSTORY validation
```

Agent dùng 200 câu 2WikiMultiHopQA (seed 42), tạo lại index từ 56.687 passage của toàn bộ dev. Kết quả mới nằm trong `results/` và `agent/results/`.

## Đối chiếu slide

- `reference/` chứa số liệu gốc. Ba dòng BM25 → E2Rank tiếng Việt trong `reference/bm25/slides.json` chép từ slide.
- Thời gian E2Rank có batching và cache trên một số bộ. Dense và Self tính riêng, loại thời gian tạo index. RankQwen3 dùng vLLM V1, giới hạn 40.960 token. Lần chạy gốc tăng từ 24.576 lên 40.960 giữa VixSTORY.
- Script MMR dựng lại với λ = 0,7, lấy 8 câu mỗi hop 2–5, seed 42. Chưa xác minh trùng 32 câu trong slide.
