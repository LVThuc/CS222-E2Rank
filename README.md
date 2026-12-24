# CS222 · E2Rank

Repo dùng cho seminar Advanced NLP. Chúng tôi đánh giá [E2Rank](https://github.com/Alibaba-NLP/E2Rank) trên 5 bộ dữ liệu, so sánh với RankQwen3 và thử thay bộ truy xuất của Search-R1. Các thí nghiệm dùng checkpoint có sẵn.

**Bài báo gốc** · [E²Rank: Your Text Embedding can Also be an Effective and Efficient Listwise Reranker](https://arxiv.org/abs/2510.22733)

**Xem nhanh** · [Kết quả tham khảo](#ket-qua) · [Cài đặt](#cai-dat) · [Chạy thử nghiệm](#chay) · [Đọc kết quả](#doc)

## Mô hình

| Checkpoint | Vai trò |
|---|---|
| [E2Rank-0.6B](https://huggingface.co/Alibaba-NLP/E2Rank-0.6B) | Mã hóa câu hỏi và tài liệu để tìm top 100. Khi xếp hạng lại, đưa 20 tài liệu đầu vào prompt, mã hóa lại câu hỏi rồi chấm điểm cả 100 ứng viên. |
| [RankQwen3-0.6B](https://huggingface.co/liuqi6777/RankQwen3-0.6B) | Sinh thứ tự tài liệu trên top 100 của BM25, mỗi cửa sổ 20 tài liệu, bước trượt 10. |
| [Search-R1 Qwen2.5-3B](https://huggingface.co/PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo) | Agent trả lời câu hỏi, tìm kiếm tối đa 4 lần và nhận 3 đoạn mỗi lần. |
| [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2) | Bộ truy xuất đối chứng cho Search-R1. |

## Dữ liệu

| Dataset | Tập đánh giá | Số câu | Kho tài liệu |
|---|---|---:|---:|
| [TREC DL19](https://huggingface.co/datasets/liuqi6777/retrieval_results) | Passage ranking 2019 | 43 | Top 100 BM25 có sẵn |
| [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) | Test | 300 | 5.183 |
| [VieQuADRetrieval](https://huggingface.co/datasets/mteb/VieQuADRetrieval) | Validation | 2.048 | 2.490 |
| [VixSTORY](https://huggingface.co/datasets/ura-hcmut/VixSTORY) | Test | 1.700 | 3.462 |
| [ViHERMES](https://huggingface.co/datasets/ura-hcmut/ViHERMES) | Test | 1.561 | 998 |
| [2WikiMultiHopQA](https://huggingface.co/datasets/xanhho/2WikiMultihopQA) | Dev, lấy mẫu với seed 42 | 200 | 56.687 đoạn từ toàn bộ dev |

Năm bộ đầu gồm 5.652 câu. DL19 và SciFact dùng [ứng viên BM25 có sẵn](https://huggingface.co/datasets/liuqi6777/retrieval_results). Ba bộ tiếng Việt tự tính BM25. 2WikiMultiHopQA dùng riêng cho Agentic RAG.

## Cấu trúc mã nguồn

| Tệp | Chức năng |
|---|---|
| [run.sh](run.sh), [fetch.py](fetch.py) | Điều phối thí nghiệm, tải code, checkpoint và dữ liệu. |
| [evaluate_vi.py](evaluate_vi.py), [evaluate_vi_fast.py](evaluate_vi_fast.py) | Chuẩn bị BM25 tiếng Việt, chạy E2Rank theo batch và tái sử dụng vector tài liệu. |
| [verify_full_result.py](verify_full_result.py) | Kiểm tra số câu, tập ứng viên trước và sau khi xếp hạng lại. |
| [evaluate_dense_four.py](evaluate_dense_four.py) | Tìm kiếm dense, self-rerank và thử chọn tài liệu bằng MMR. |
| [evaluate_rankqwen3.py](evaluate_rankqwen3.py), [rank.py](rank.py) | Kiểm tra đầu vào BM25, chạy RankQwen3 từng câu và lưu tiến độ. |
| [agent/](agent/) | Tải dữ liệu, tạo index E5 và E2Rank, chạy Search-R1 bằng ba cấu hình. |
| [report.py](report.py), [breakdown.py](breakdown.py) | Tổng hợp điểm, thời gian, phân tích theo số hop và loại câu hỏi. |

<a id="cai-dat"></a>
## Cài đặt môi trường

Máy thử nghiệm dùng Linux, Python 3.12 và RTX 3060 12 GB. Cần Git, driver NVIDIA và GPU hỗ trợ BF16 để chạy mô hình. Chỉ xem kết quả có sẵn thì dùng Python 3, bỏ qua bước cài thư viện và tải mô hình.

```bash
git clone https://github.com/LVThuc/CS222-E2Rank.git
cd CS222-E2Rank
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())"
bash run.sh setup
```

Lệnh `setup` tải đúng phiên bản [E2Rank](https://github.com/Alibaba-NLP/E2Rank/tree/1061c58da89ca2e484372cb3a9fe7e29a7394d0e) và [llm4ranking](https://github.com/liuqi6777/llm4ranking/tree/342428549f0611372b83b7bce6a0d547eb4af1c5), tải dữ liệu và model cho 5 bộ đầu, rồi lưu ứng viên tiếng Việt vào `prepared/`. Mỗi lần mở terminal mới, vào thư mục repo và chạy lại `source .venv/bin/activate`.

<a id="chay"></a>
## Chạy thử nghiệm

Chạy lần lượt từ thư mục gốc. Ba lệnh đầu tạo đủ năm cột trong bảng nDCG@10.

```bash
bash run.sh bm25    # BM25 → E2Rank
bash run.sh dense   # E2Rank Dense và Self, trừ DL19
bash run.sh rank    # BM25 và BM25 → RankQwen3
```

Nếu RankQwen3 bị ngắt, chạy lại `bash run.sh rank` để tiếp tục từ câu đã lưu.

Hai thí nghiệm mở rộng chạy riêng.

```bash
bash run.sh agent   # tự tải Search-R1, E5 và 2Wiki, tạo index rồi chạy cả 3 cấu hình
bash run.sh mmr     # so sánh Top-20 với MMR-20 trên VixSTORY validation
```

Pilot MMR dùng λ = 0,7 và lấy 8 câu cho mỗi nhóm 2–5 hop với seed 42. Đây là script dựng lại, chưa xác minh được mẫu có trùng 32 câu trên slide hay không.

<a id="doc"></a>
## Đọc kết quả

```bash
python3 report.py --reference  # xem số liệu seminar ngay sau khi clone
python report.py               # sau khi chạy bm25, dense và rank
python breakdown.py            # sau khi chạy dense và rank
python breakdown.py agent      # sau khi chạy agent
```

| Đường dẫn | Nội dung |
|---|---|
| [reference/](reference/) | Kết quả tham khảo và [phân tích theo nhóm](reference/breakdown.txt). |
| `results/bm25/` | Điểm đã kiểm tra trong `*.verified.json` và kết quả E2Rank trong `*.jsonl`. |
| `results/dense/<dataset>/` | `summary.json` chứa điểm và thời gian. So sánh `retrieval.json` với `reranked-queries.jsonl` để xem thứ hạng thay đổi. |
| `results/rank/<dataset>/` | `summary.json` chứa điểm BM25 và RankQwen3. `queries.jsonl` lưu kết quả từng câu. |
| `agent/results/` | `e5`, `e2`, `self` tương ứng E5, E2Rank Dense và Self. Xem `*-summary.json` hoặc từng lượt tìm kiếm trong `*.jsonl`. |
| `results/pilot/{top20,mmr}/summary.json` | So sánh nDCG@10, tỷ lệ bằng chứng trong prompt và số prompt có đủ bằng chứng. |

<a id="ket-qua"></a>
## Kết quả tham khảo

### Xếp hạng tài liệu

nDCG@10 trên thang 0–100, càng cao càng tốt. **Dense** dùng thứ tự truy xuất ban đầu của E2Rank. **Self** dùng E2Rank xếp lại chính tập ứng viên đó.

| Dataset | BM25 | BM25 → RankQwen3 | BM25 → E2Rank | Dense | Self |
|---|---:|---:|---:|---:|---:|
| DL19 | 50,58 | 67,68 | **70,75** | — | — |
| SciFact | 67,89 | 71,73 | **73,43** | 71,32 | 73,05 |
| VieQuADRetrieval | 49,61 | 59,52 | **60,43** | 53,23 | 58,96 |
| VixSTORY | 25,24 | 24,49 | **27,48** | 24,61 | 25,32 |
| ViHERMES | 55,68 | 57,97 | 56,17 | **59,15** | 56,14 |

Ba dòng BM25 → E2Rank tiếng Việt trong [slides.json](reference/bm25/slides.json) lấy từ slide. DL19 chỉ có ứng viên BM25.

### Thời gian trung bình mỗi câu

Đơn vị giây. Dense và Self tính riêng, bỏ thời gian tạo index. RankQwen3 chạy từng câu, còn E2Rank có dùng batch và cache vector ở một số cấu hình. Các số này phản ánh cách chạy của từng pipeline trên máy thử nghiệm.

| Dataset | RankQwen3 | BM25 → E2Rank | Dense | Self |
|---|---:|---:|---:|---:|
| DL19 | 6,13 | 0,75 | — | — |
| SciFact | 12,55 | 3,35 | 0,0032 | 0,74 |
| VieQuADRetrieval | 7,75 | 0,27 | 0,0029 | 0,38 |
| VixSTORY | 14,06 | 1,01 | 0,0049 | 1,12 |
| ViHERMES | 13,62 | 1,75 | 0,0073 | 1,23 |

RankQwen3 dùng vLLM V1. Lần chạy gốc tăng giới hạn ngữ cảnh từ 24.576 lên 40.960 token giữa VixSTORY. Script hiện dùng 40.960 từ đầu.

### Search-R1 trên 2WikiMultiHopQA

EM là tỷ lệ trả lời khớp chính xác, F1 đo mức trùng token và AllEv là tỷ lệ câu tìm đủ bằng chứng. Cả ba tính trên thang 0–100.

| Bộ truy xuất | EM | F1 | AllEv | Giây/câu |
|---|---:|---:|---:|---:|
| E5-base-v2 | 38,00 | 43,76 | **58,5** | 4,38 |
| E2Rank Dense | 36,50 | 40,44 | 45,5 | **4,37** |
| E2Rank Self | **40,50** | **45,86** | 53,5 | 5,34 |

Trên 200 câu, Self có EM cao nhất. Chênh lệch EM chưa đạt ý nghĩa thống kê theo kiểm định McNemar so với E5 (p = 0,603) và Dense (p = 0,312).
