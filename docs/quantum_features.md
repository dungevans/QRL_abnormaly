# Trích đặc trưng lượng tử cho tác tử đánh giá rủi ro

Mỗi cửa sổ có hai nguồn thông tin. GRU đọc lịch sử của client. Mạch lượng tử cố định tạo 12 số mô tả cửa sổ hiện tại. Mạng cổ điển học cách dùng các số này khi chấm điểm 5 hành động. Nếu đặc trưng mới không hữu ích, mô hình vẫn có thể dựa vào toàn bộ lịch sử gốc.

## Dữ liệu đi qua mô hình

Trong [cấu hình MedDialog](../configs/meddialog/gatedef_t5_med_mtba.yaml), bộ giả lập PennyLane `default.qubit` dùng 4 qubit, 2 lớp và `shots: null`. Bộ giả lập tính trực tiếp giá trị kỳ vọng. Cấu hình này không thêm nhiễu phần cứng hay sai số lấy mẫu.

```text
8 cửa sổ × 89 số đã chuẩn hóa ──► GRU ───────► h (64 số) ───┐
                                                           ├─► cộng ─► MLP ─► 5 điểm Q
84 số hành vi ở cửa sổ cuối ──► mạch ─► z (12 số) ─► Wz ──┘
```

- Con số 89 lấy từ lần chạy thử. Kích thước đầu vào thay đổi theo các nhóm tín hiệu được bật. GRU giữ cả 5 biến ngữ cảnh gồm pha, ba chỉ báo nhóm client và điểm rủi ro trước đó.
- Nhánh phụ bỏ 5 biến này trước khi chiếu 84 số còn lại thành 4 góc quay. Ma trận chiếu và trọng số mạch được khởi tạo theo hạt giống của tác tử rồi giữ cố định và lưu vào checkpoint.
- Ma trận `W` có 64 × 12 = 768 trọng số học được, khởi tạo bằng 0. Điểm Q ban đầu trùng với GRU có cùng hạt giống. Double DQN cập nhật GRU, `W` và mạng đầu ra. Mạch không nhận gradient.
- Bộ điều khiển gọi mạch một lần cho mỗi cửa sổ mới của tác tử RL, kể cả khi đang thu thập mẫu cho bộ nhớ. Bộ nhớ lưu hàng 89 + 12 = 101 số. Mạng chính và mạng đích dùng lại cùng đặc trưng lúc học. Chỉ nhánh GRU đọc cả chuỗi.
- `deferred_round` giữ nguyên cơ chế chọn pha hiện tại. Nếu dùng `phase_mode: agent`, tác tử chọn pha mặc định dùng GRU.

## Đọc kết quả

Cấu hình này ghi kết quả vào `outputs/meddialog/new_defense/quantum_features_med/`. Trong `defense_trace.csv`, các cột sau giúp phân biệt đầu vào với quyết định.

| Cột | Ý nghĩa |
|---|---|
| `obs_*` | Quan sát đã chuẩn hóa trước khi thêm đặc trưng lượng tử |
| `qfeat_x_0` đến `qfeat_x_3` | Bốn giá trị kỳ vọng theo trục X |
| `qfeat_z_0` đến `qfeat_z_3` | Bốn giá trị kỳ vọng theo trục Z |
| `qfeat_zz_0_1`, `qfeat_zz_1_2`, `qfeat_zz_2_3`, `qfeat_zz_3_0` | Bốn tương quan giữa các cặp qubit lân cận |
| `policy_source` và `q_*` | Nguồn quyết định và điểm hành động. Kiểm tra nguồn vì luật an toàn hoặc khởi động có thể chọn hành động trước mạng RL. |

Trong `history.csv`, kiểm tra `risk_agent_quantum_feature_dim` bằng 12, `risk_agent_training_steps` tăng và `risk_agent_feature_adapter_norm` bắt đầu khác 0. Chuẩn trọng số khác 0 cho thấy lớp kết hợp đã thay đổi. Muốn kết luận đặc trưng có ích cần so sánh kết quả trên dữ liệu đánh giá.

## Đối chứng và checkpoint

Dùng `defense.risk_agent.network_type=gru` để chạy đối chứng với cùng hạt giống, cách chia dữ liệu, phần thưởng và ngân sách học. Đặt `paths.output_dir` riêng cho mỗi lần chạy. Muốn kiểm tra đóng góp của tín hiệu mới trên mô hình đã học, gọi `agent.policy(sequence, zero_quantum=True)` trên cùng lô quan sát. Phép thử này đo độ nhạy của điểm Q, còn đối chứng GRU cần được huấn luyện độc lập.

Cấu hình mới dùng `quantum_features` cho tác tử rủi ro và `gru` cho tác tử pha khi không chỉ định kiểu mạng. Mặc định chung của `QuantumQConfig` là 6 qubit và 3 lớp. Tệp MedDialog trên chọn rõ 4 qubit và 2 lớp. Khi tiếp tục thí nghiệm cũ, dùng đúng cấu hình đã lưu trong `config.resolved.json`, bao gồm kiểu mạng của từng tác tử. Hai tên `hybrid_lstm_vqc` và `hybrid_qdrqn` vẫn chọn mạch được huấn luyện cùng mạng Q. Chuyển sang `quantum_features` cần khởi tạo lượt huấn luyện mới.

## Kiểm tra chi phí trên CPU

Lần đo dùng 40 cửa sổ từ `outputs/meddialog/smoke_hq_drdqn/defense_trace.csv`, ghép thành 20 cặp liên tiếp theo client. Các cấu hình dùng cùng chiều ẩn 64, lịch sử 8, lô 16, hai luồng CPU, PyTorch 2.11.0 và PennyLane 0.43.1. Hai kiến trúc lượng tử cùng dùng 4 qubit và 2 lớp. Bảng ghi trung vị sau khi chạy khởi động, gồm 40 lần mã hóa quan sát riêng lẻ và 40 bước cập nhật sau 5 bước làm nóng.

| Mô hình | Trích đặc trưng bổ sung / cửa sổ | Cập nhật Double DQN / lô |
|---|---:|---:|
| GRU | Không có | 2,18 ms |
| GRU + đặc trưng lượng tử đã lưu | 6,31 ms | 2,30 ms |
| Mạch huấn luyện cùng Q | Thực hiện bên trong mạng Q | 29,41 ms |

Các phép đo tách riêng hai thao tác, chưa tính suy luận chọn hành động, xử lý dữ liệu hay huấn luyện T5. Không thể suy ra F1 hoặc thời gian toàn bộ thí nghiệm từ bảng này. Phép thử tích hợp riêng dùng T5 trên CPU với văn bản giả lập, 2 client và 2 vòng. Đã hạ ngưỡng khởi động và kích thước lô xuống 2 để kiểm tra cập nhật trên mẫu nhỏ.

Chạy kiểm thử từ thư mục gốc với `python3 -m unittest discover -s tests -v`. Môi trường cần có PennyLane để chạy các ca kiểm thử lượng tử.
