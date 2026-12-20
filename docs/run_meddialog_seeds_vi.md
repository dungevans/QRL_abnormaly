# Chạy nhiều seed trên MedDialog với một GPU

Giải nén gói vào thư mục riêng trên server Linux. Mở môi trường Python của dự án, vào thư mục chứa `train.py` và `run_meddialog_seeds.py`. Dùng cùng phiên bản PyTorch có CUDA tương thích với GPU của server. Các nhánh lượng tử cần PennyLane. Bộ kiểm thử ở máy phát triển dùng PennyLane 0.43.1. Gói sử dụng trọng số và dataset sẵn có trong cache Hugging Face hoặc tải từ định danh trong cấu hình.

## Kiểm tra trước

```bash
python run_meddialog_seeds.py --plan
python run_meddialog_seeds.py --check
```

`--plan` in tên mạng, seed và đường dẫn riêng cho từng lượt. `--check` kiểm tra RAM khả dụng, chỗ trống ổ đĩa và CUDA. Nó chạy các mạng RL trên tensor giả lập, sau đó kiểm tra forward và backward của Flan-T5 Base với batch 4, đầu vào 512 token, đầu ra 256 token và hàng đợi 4 microbatch. Kiểm tra mô phỏng pha F, giữ bộ nhớ cho hai moment của Adam và bỏ qua bước cập nhật trọng số. Khi chạy riêng `--check`, các tác tử được chọn cùng có mặt trong bộ nhớ lúc đo.

Mỗi lần chạy `--run` cũng kiểm tra lại trước từng cặp phương pháp và seed trong một tiến trình riêng, giải phóng bộ nhớ kiểm tra rồi mới mở `train.py`. Ngưỡng mặc định do người viết script chọn là 14 GiB RAM khả dụng trước khi thử, 1 GiB đĩa trống tối thiểu trước mỗi lượt và 2 GiB VRAM dự phòng ước tính. Hai ngưỡng bộ nhớ có thể điều chỉnh bằng `--min-ram-gib` và `--vram-margin-gib`. Dành thêm dung lượng cho cache mô hình, dataset và các thư mục kết quả. Script dừng khi kiểm tra thất bại hoặc khi tiến trình train trả về lỗi.

## Chọn một lịch chạy

Hai nhánh Quantum, mỗi nhánh ba seed, tổng cộng sáu lượt tuần tự.

```bash
python run_meddialog_seeds.py --run --seeds 42 43 44
```

Nếu cần chạy luôn GRU cổ điển cùng điều kiện, dùng lệnh sau cho chín lượt. Lệnh bỏ qua những cặp đã có dấu hoàn tất và đủ tệp kết quả trong cùng thư mục gốc.

```bash
python run_meddialog_seeds.py --run --methods classical qvalue features --seeds 42 43 44
```

Để chạy qua SSH, có thể mở `tmux new -s meddialog` trước khi chạy lệnh, rời phiên bằng Ctrl+B rồi D và kết nối lại bằng `tmux attach -t meddialog`. Để theo dõi tiến độ, mở terminal khác và dùng lệnh sau cho đúng thư mục đang chạy.

```bash
tail -f outputs/meddialog/temp_mtba_seeds/qvalue/seed_42/train.log
```

Sau khi tiến trình bị ngắt, lặp lại lệnh ban đầu kèm `--resume`. Ví dụ cho lịch sáu lượt.

```bash
python run_meddialog_seeds.py --run --seeds 42 43 44 --resume
```

Một lượt dở có checkpoint sẽ khôi phục từ vòng hoàn tất gần nhất. Khi chưa có checkpoint và chưa có lịch sử, lượt đó bắt đầu lại. Nếu lịch sử đã có mà mất checkpoint, hoặc cấu hình khác kế hoạch đã lưu, script dừng để bảo vệ kết quả. Dùng `--output-root outputs/meddialog/experiment_02` nếu muốn một thí nghiệm mới. Mỗi thư mục gốc có khóa để tránh hai lịch cùng ghi vào đó. Chỉ nên chạy một lịch trên GPU này.

## Phép so sánh và tệp kết quả

Nguồn chung là `configs/meddialog/temp_gatedef_t5_med_mtba.yaml`. Script giữ 25 vòng, 100 client IID, 120 mẫu/client, 1 epoch cục bộ, batch 4, LoRA rank 8, learning rate 0,0001, `parallel_1f1b` với độ sâu 4, `phase_mode=agent`, phase agent GRU và `benchmark.enabled=false`. Seed thay đổi đồng thời cách chia dữ liệu và khởi tạo. So sánh theo cặp có cùng seed.

| Tùy chọn | Mạng tác tử rủi ro | Thành phần riêng |
|---|---|---|
| classical | gru | GRU và MLP |
| qvalue | gru_quantum_q | GRU, mạch 5 qubit, 3 lớp và 5 điểm Q |
| features | qks_features | GRU và 32 đặc trưng cố định từ 8 mạch P4 |

Hai cấu hình lượng tử riêng chỉ cung cấp khối `defense.risk_agent.quantum`. Script đặt rõ loại mạng vì YAML gốc để trống và giá trị mặc định hiện tại của dự án là `quantum_features`. Tệp `planned.json` lưu toàn bộ cấu hình đã giải quyết theo đường dẫn của YAML gốc và là đầu vào thực tế cho `train.py`.

Mỗi thư mục `outputs/meddialog/temp_mtba_seeds/<phương pháp>/seed_<số>/` chứa các tệp sau tùy tiến độ.

| Tệp | Nội dung |
|---|---|
| `planned.json`, `config.resolved.json` | Cấu hình dự kiến và cấu hình trainer thực sự lưu |
| `preflight.json` | GPU, phiên bản Torch, CUDA, BF16 thực tế, bộ nhớ đỉnh của phép kiểm tra trước lượt |
| `train.log`, `memory.csv` | Log riêng và mẫu bộ nhớ khoảng 30 giây/lần. RSS là đỉnh của tiến trình train tới thời điểm lấy mẫu. GPU là số đo tức thời theo PID, có thể trống nếu trình điều khiển chưa cung cấp số liệu |
| `history.csv`, `defense_trace.csv`, `attack_trace.csv` | Kết quả từng vòng, quyết định từng cửa sổ và thông tin thí nghiệm |
| `checkpoint.pt` | Trạng thái khôi phục riêng sau mỗi vòng hoàn tất |
| `done.json` | Đánh dấu thành công sau khi kiểm tra số vòng và checkpoint. Thời gian ghi ở đây chỉ tính lần gọi trainer gần nhất |

Để đọc kết quả, theo dõi `risk_agent_training_steps` và `policy_source` vì bộ nhớ cần 1.000 chuyển tiếp trước khi chính sách học được dùng. Với Q-value, kiểm tra `risk_agent_quantum_q_dim=5`. Với QKS, kiểm tra `risk_agent_quantum_feature_dim=32`. Cấu hình gốc tắt benchmark sinh văn bản. Độ chính xác token được ghi trong `metric` khi `metric_name=token_accuracy`. ASR hiện tại dựa trên teacher forcing.

## Giới hạn của phép đo bộ nhớ

Máy phát triển đã chạy hai phép thử CPU độc lập. Mô phỏng 100 client dùng đúng kích thước LoRA, trạng thái Adam, gradient server và tổng hợp đạt đỉnh RSS 8,18 GiB. Phép thử riêng với Flan-T5 Base FP32 trên CPU, batch tối đa và ba tác tử đạt đỉnh RSS 11,67 GiB. Đây là hai phép đo riêng. Để đánh giá RTX 5060 Ti, dùng số liệu CUDA của `--check` ngay trên server. Bộ nhớ thực tế còn phụ thuộc quá trình nạp dữ liệu, bộ đệm CUDA, việc lưu checkpoint, lịch sử tăng theo số vòng và các tiến trình khác.
