# Kiểm tra khả năng chạy MedDialog trên server

Bản này dành cho YAML seed 88, 20 vòng, Flan-T5 Base, LoRA rank 8, 100 client, 10 client được gán vào nhóm thí nghiệm và một GPU CUDA. Có hai mức bằng chứng. `CHECK_PASS` xác nhận máy vượt qua các trường hợp đã thử. `FULL_PASS` chỉ xuất hiện sau khi lần chạy đủ 20 vòng đã hoàn thành, kiểm tra đầu ra thành công và đạt các ngưỡng dự phòng đã đặt. Kết quả có giá trị cho môi trường và tải tại thời điểm đo.

## Cách chạy

Trên MyAsus, mở thư mục `/home/dung/Hybrid-Solution`. Script `check_meddialog_server.py` nằm cạnh `train.py` và chạy trực tiếp trong môi trường Python của dự án. Chỉ dùng checkpoint do bạn tạo hoặc từ nguồn bạn tin cậy vì trainer đọc toàn bộ trạng thái bằng PyTorch.

Lệnh sau hiện tên máy, thư mục dự án, đường dẫn Python, file YAML, tên mạng và lịch theo vòng. Lệnh chỉ đọc cấu hình, không huấn luyện và không kết nối SSH.

```bash
python check_meddialog_server.py --plan
```

Nếu `checkpoint_found` là `true` và đây đúng là policy cần kiểm tra, chạy bài thử bằng lệnh sau.

```bash
python check_meddialog_server.py --check
```

Nếu file nằm chỗ khác, truyền đường dẫn thực tế trên server. Ví dụ dưới đây giả sử file ở thư mục home của tài khoản đang đăng nhập.

```bash
python check_meddialog_server.py --check --checkpoint "$HOME/checkpoint.pt"
```

YAML gốc trỏ tới `/home/user12/dat/outputs/meddialog/new_defense/gate_interval_mtba_1/checkpoint.pt`. Chế độ `policy_only` giữ `strict_checkpoint=true`, `load_model_state=false`, `learning_enabled=true` và `exploration_enabled=true`. Mô hình T5 khởi tạo từ Flan-T5 Base. Chính sách rủi ro nạp trọng số cũ rồi tiếp tục học. Thiếu checkpoint hoặc sai kiến trúc sẽ làm phép thử thất bại.

YAML bỏ trống `risk_agent.network_type`. Bản code đi kèm dùng mặc định `quantum_features`. Đây là nhánh trích đặc trưng lượng tử mặc định của dự án. Hai kiến trúc riêng `gru_quantum_q` và `qks_features` của thí nghiệm nhiều seed trước đây nằm ngoài phạm vi bài thử này. Nếu đã xác minh checkpoint gốc dùng GRU cổ điển và mục tiêu của bạn là kiểm tra cấu hình classical, có thể thêm `--risk-network gru` vào cả hai lệnh kiểm tra và chạy đủ. Script không tự đổi mạng để vượt qua lỗi.

Mỗi lần chạy tạo thư mục mới dưới `outputs/meddialog/server_checks/`. Tệp `requested.json` ghi cấu hình yêu cầu với đường dẫn đầu ra riêng. Xem `report.json` để biết kết quả và mức bộ nhớ từng ca. Khi có lỗi Python, xem thêm `error.log`. Thư mục `rehearsal/` chứa kết quả tập dượt và `training/` chứa kết quả của lần chạy đủ. Không dùng dữ liệu tập dượt để báo cáo độ chính xác. Không dùng checkpoint của lần tập dượt làm đầu vào cho nghiên cứu chính. Dữ liệu dự đoán có thể chứa văn bản MedDialog, chỉ cần chia sẻ `report.json` để xem mức bộ nhớ.

**Chỉ khi sẵn sàng huấn luyện thật**, chạy lệnh sau với cùng lựa chọn checkpoint và mạng đã kiểm tra. Lệnh bắt đầu một tiến trình huấn luyện mới ở vòng 1. Có thể dùng ngay kết quả này cho thí nghiệm seed 88.

```bash
python check_meddialog_server.py --full
```

`--full` kiểm tra điều kiện khởi động rồi chạy trực tiếp toàn bộ cấu hình. Không lặp lại các phép thử tổng hợp. Với `benchmark.enabled=true`, trainer trong gói không hỗ trợ khôi phục toàn bộ giữa chừng bằng `checkpoint_mode=resume`. Hãy giữ phiên SSH bằng tmux khi chạy dài. Chỉ chạy một tiến trình thử hoặc train trên GPU này tại một thời điểm.

## Cơ sở chọn các trường hợp

Các ca được lập từ YAML [meddialog_server_seed88.yaml](../configs/meddialog/meddialog_server_seed88.yaml) và các nhánh thực thi bên dưới. Tất cả điều kiện đều được kiểm tra trong [check_meddialog_server.py](../check_meddialog_server.py). Mục tiêu là kiểm tra khả năng thực thi và mức tài nguyên, không đánh giá hiệu quả của phương pháp.

| Ca | Cơ sở và rủi ro | Thao tác và điều kiện đạt |
|---|---|---|
| 01. Môi trường | [Runtime](../src/splitfed/runtime.py) có thể chọn CPU khi CUDA không khả dụng. [METEOR](../src/splitfed/training/text_metrics.py) cần WordNet. | Đọc được checkpoint, CUDA chạy phép nhân BF16 đúng kết quả, trainer thực sự dùng CUDA và BF16, tác tử trên CUDA, WordNet sẵn sàng. |
| 02. Dữ liệu | [Bộ nạp](../src/splitfed/data/meddialog.py) loại trùng trước [chia IID](../src/splitfed/data/partition.py). 100 × 120 cần đủ 12.000 mẫu riêng. | Nạp đúng revision trong YAML, token hóa, kiểm tra collator, đủ 12.000 mẫu train và 1.000 mẫu mỗi tập validation và test. Tất cả chỉ số train xuất hiện đúng một lần. |
| 03. Policy và lịch | [Bộ điều khiển](../src/splitfed/defense/controller.py) kiểm tra schema, cấu hình đặc trưng và loại mạng. Một vòng F vẫn có thể chỉ có client chạy D. | Nạp policy thật với kiểm tra nghiêm ngặt. Đối chiếu lịch và phân công đủ 10 client. Kiểm tra có vector đặc trưng lượng tử hữu hạn trong trace nếu dùng mạng mặc định. |
| 04. Luồng huấn luyện | [Trainer](../src/splitfed/training/trainer.py) khởi tạo các context riêng rồi chạy [1F1B](../src/splitfed/training/scheduler.py). Lỗi có thể xuất hiện khi thay trạng thái client, chuyển pha, đánh giá hoặc ghi kết quả. | Chạy thật 3 vòng D, D, F, mỗi vòng đủ 100 client, mỗi client chỉ 1 batch 4 mẫu. Rút validation và benchmark xuống 4 mẫu, bỏ chấm tập test. Kiểm tra đủ 3 dòng lịch sử, 100 client mỗi vòng, độ sâu 4, loss, PPL, token accuracy hữu hạn, ASR và token ASR hai kịch bản trong [0, 1], có file dự đoán và checkpoint. |
| 05. Tải tối đa pha D | Trong `_configure_parallel_context`, D đóng băng tham số client nhưng server vẫn nhận gradient. [ServerGradientGate](../src/splitfed/training/server_gate.py) lưu gradient trên CPU. | Dùng 4 client được thiết lập tin cậy trong bộ nhớ thử nghiệm, mỗi client chạy đủ một cửa sổ 5 batch tổng hợp. Mỗi batch là 4 đầu vào dài 512 token và 4 nhãn dài 256 token. Kiểm tra 20 microbatch, 64 mẫu anchor, loss hữu hạn và một bước optimizer server. |
| 06. Tải tối đa pha F | Pha F trong `_complete_u_shape_backward` có thêm gradient đầu vào, phát lại forward và optimizer client. Một lượt bình thường có thể bỏ qua nhánh này do cách ly sớm. | Dùng lại kích thước ca 05 cho pha F. Xác nhận trực tiếp từng update đã chạy F. Hai ca 05 và 06 cho phép tổng hợp cả 4 client giả lập để bắt buộc chạy bước cập nhật server. Thay đổi này chỉ nằm trong bộ nhớ sau khi lưu kết quả tập dượt. |
| 07. Sinh văn bản | [Benchmark](../src/splitfed/training/benchmark.py) và [generation](../src/splitfed/training/generation.py) dùng 4 beam, tương ứng 4 × 4 = 16 nhánh giải mã. Câu trả lời thông thường có thể kết thúc sớm. | Ép `min_new_tokens=max_new_tokens=256` trên 4 đầu vào dài 512 token. Kết quả có kích thước 4 × 257, gồm token bắt đầu. Đo đỉnh VRAM riêng. |
| 08. Học RL | [maybe_train](../src/splitfed/defense/rl.py) đợi 1.000 chuyển tiếp, lấy batch 64 và học mỗi 2 bước. Ba vòng rút gọn thường chưa đạt ngưỡng. | Dùng tác tử đã nạp, kiểm tra 5 Q-value hữu hạn, nạp đủ 5.000 chuyển tiếp thử, chạy optimizer, yêu cầu bộ đếm học tăng một và loss hữu hạn. |
| 09. Ghi checkpoint cuối kỳ | [Trainer.save](../src/splitfed/training/trainer.py) ghi cả replay và các trace. Mỗi client chạy tối đa 120 / 4 = 30 batch, tương ứng 6 cửa sổ mỗi vòng. | Nhân bản các dòng trace thật trong thư mục tạm lên 20 × 100 × 30 = 60.000 dòng pipeline và 20 × 100 × 6 = 12.000 dòng phòng thủ. Ghi rồi đọc lại checkpoint và kiểm tra số dòng, sự hiện diện của replay. Dữ liệu lặp chỉ mô phỏng tải I/O. |
| 10. Đỉnh RAM khi tổng hợp | [robust_aggregate_states](../src/splitfed/training/state.py) cần thêm bản sao, delta, giá trị đã cắt và bộ nhớ tạm. Một vòng từ chối hầu hết client sẽ đánh giá thấp phần này. | Giữ đồng thời trạng thái trước và sau, hai bộ đệm kích thước moment Adam phía client và bộ đệm kích thước gradient server cho 100 client, trong khi mô hình và replay vẫn ở bộ nhớ. Tổng hợp đủ 100 trạng thái, kiểm tra số trọng số và ngưỡng RAM. |
| 11. Chạy đủ | Tải dài còn phụ thuộc dữ liệu, lịch sử, phân mảnh và tài nguyên dùng chung. | Chỉ với `--full`. Chạy đủ 20 vòng, 120 mẫu/client theo cấu hình, giữ cơ chế dừng sớm, validation 1.000 mẫu, sinh 256 mẫu trước và sau mỗi vòng, đánh giá test 1.000 mẫu cho mô hình ban đầu và mô hình tốt nhất. Kiểm tra file dự đoán và lịch sử. |

## Giả định về mã nguồn

Bản workspace ban đầu từ chối các trường mới của YAML. Gói này bổ sung hỗ trợ `fixed_schedule` trong [config.py](../src/splitfed/config.py) và [controller.py](../src/splitfed/defense/controller.py). Hai vòng đầu là D, sau đó chọn D nếu số vòng chia hết cho 6. Trong 20 vòng, các vòng D là 1, 2, 6, 12, 18. Lịch áp dụng cho client tin cậy. Client đang bị cách ly hay trong giai đoạn theo dõi có thể tiếp tục chạy D. Nếu code trên server đếm chu kỳ từ sau hai vòng đầu, cần đối chiếu trước khi so sánh kết quả. Với `gated_round`, server vốn đã chờ xét duyệt trước cập nhật. Gói từ chối kết hợp `online_enforce_server_admission=true` với chế độ `online` chưa hỗ trợ.

## Cách đọc số đo và ngưỡng

- Trước khi thử, yêu cầu ít nhất 14 GiB RAM khả dụng và 5 GiB trống ở ổ ghi kết quả. Đây là ngưỡng kỹ thuật mình chọn theo phép thử CPU khoảng 8,61 GiB, chừa thêm bộ nhớ cho replay, lịch sử và tiến trình khác. Cần tính riêng cache nếu máy chưa có model và dataset.
- Trong khi chạy, yêu cầu còn ít nhất 4 GiB RAM, 2 GiB VRAM ước tính và 1 GiB ổ đĩa. Mốc 4 và 2 GiB tương ứng khoảng 13% RAM 30 GiB và VRAM 16 GiB. Đây là mức dự phòng chủ động, không phải giới hạn do PyTorch quy định.
- `min_available_ram_gib` lấy mẫu khoảng mỗi 0,5 giây và xét cả giới hạn cgroup v2 nếu có. `process_peak_rss_gib` là đỉnh tích lũy của tiến trình từ lúc bắt đầu. `peak_allocated_gib` và `peak_reserved_gib` đo riêng từng giai đoạn bằng bộ đếm CUDA của PyTorch. `estimated_vram_spare_gib` lấy giá trị nhỏ hơn giữa VRAM trống lấy mẫu và ngân sách đầu/cuối giai đoạn đã trừ đỉnh reserved. Lấy mẫu có thể bỏ lỡ đỉnh ngắn của tiến trình khác.
- `FAIL` có nghĩa một kiểm tra thất bại. Đọc tên bước và thông báo cuối. `MARGIN_LOW` nghĩa là lần chạy đủ đã xong nhưng có giai đoạn thiếu dự phòng. Nếu máy bị hệ điều hành dừng tiến trình, báo cáo có thể còn `RUNNING`. Không coi đó là đạt.
- Không thể suy ra xác suất hoàn tất 20 vòng từ một phép thử rút gọn. Bộ nhớ của các bước tách riêng có thể khác khi nhiều tải cùng diễn ra. Không chạy thêm công việc GPU cùng lúc nếu muốn so sánh các số đo.

## Đã xác minh tại workspace

- YAML trùng từng byte với tệp đính kèm. Trên CPU, dữ liệu đúng revision có đủ 12.000 / 1.000 / 1.000 ví dụ và 100 phân vùng không giao nhau. Flan-T5 Base thực hiện được phép sinh 4 beam đủ 256 token. Phép đo riêng với dữ liệu đã nạp, Flan-T5 Base và tổng hợp 100 client đạt đỉnh RSS 8,61 GiB, chưa bao gồm policy của server.
- Luồng tích hợp CPU dùng mô hình T5 thu nhỏ, dữ liệu tổng hợp và checkpoint thử do mình tạo. Đã kiểm tra chuyển D sang F, dự đoán, 18 cột đặc trưng lượng tử, bước học RL, ghi đọc checkpoint mô phỏng lịch sử và nhánh chấm test. Có thể chạy lại bộ kiểm thử tự động bằng `python -m unittest discover -s tests -v`.
- Workspace không có CUDA hoạt động và không chứa checkpoint theo đường dẫn đã gửi. Chưa có số đo VRAM RTX 5060 Ti hay kết quả huấn luyện đủ 20 vòng.
- Môi trường CPU kiểm tra dùng PyTorch 2.11.0, Transformers 4.57.6, Datasets 4.8.4, PennyLane 0.43.1 và NLTK 3.9.4. Giữ bản PyTorch CUDA đang tương thích với server. Nếu thiếu WordNet, chạy `python -m nltk.downloader wordnet omw-1.4` hoặc trỏ `NLTK_DATA` đến thư mục đã có tài nguyên.
