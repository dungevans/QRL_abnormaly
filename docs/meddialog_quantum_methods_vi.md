# Hai cách dùng mạch lượng tử trong tác tử RL bảo vệ SplitFed trên MedDialog

**Báo cáo triển khai · 18/12/2026**

Cả hai phương pháp dùng GRU để đọc lịch sử huấn luyện của từng máy khách. Câu hỏi thực nghiệm là liệu tác tử nên giao cho mạch lượng tử việc chấm điểm các hành động, hay dùng mạch để bổ sung thông tin cho bộ chấm điểm cổ điển.

| Thành phần | A · GRU và Q-value lượng tử | B · GRU và Quantum Kitchen Sinks |
|---|---|---|
| Tên trong cấu hình | `gru_quantum_q` | `qks_features` |
| Cơ sở phương pháp | Skolik, Jerbi và Dunjko, 2022 | Wilson và cộng sự, 2018 |
| Đầu vào mạch | Trạng thái GRU của chuỗi, nén thành 5 số | Thống kê hành vi của cửa sổ mới nhất |
| Mạch | 5 qubit, 3 lớp, tham số học được | 8 bộ góc cố định cho mạch P4 dùng 4 qubit |
| Đầu ra mạch | 5 kỳ vọng Z, mỗi kỳ vọng ứng với một hành động | 32 giá trị trung bình của bit đo |
| Cách tính Q | Nhân từng kỳ vọng với hệ số riêng | Cộng đặc trưng đã chiếu vào GRU rồi tính 5 Q bằng mạng cổ điển |
| Khi lấy mẫu từ bộ nhớ | Tính lại mạch theo trọng số hiện tại | Đọc lại đặc trưng đã lưu |
| Trạng thái kiểm tra | Đã kiểm tra trên CPU với dữ liệu tổng hợp | Đã kiểm tra trên CPU với dữ liệu tổng hợp |

Chưa chạy vòng huấn luyện Flan-T5 nào cho hai cấu hình mới. Các con số về kích thước và số tham số dưới đây mô tả kiến trúc. Hiệu quả phòng thủ, chất lượng sinh văn bản và thời gian chạy trên MedDialog cần được đo trong thí nghiệm.

## 1. Lệnh chạy

Từ thư mục chứa `train.py`, chạy riêng từng lệnh để so sánh thời gian trong cùng điều kiện phần cứng. Cả hai tệp YAML đều chỉ định `OpenMed/MedDialog` và `google/flan-t5-base`.

**Phương pháp A** dùng [cấu hình Q-value](../configs/meddialog/gatedef_t5_med_gru_quantum_q.yaml).

```bash
python3 train.py --config configs/meddialog/gatedef_t5_med_gru_quantum_q.yaml
```

**Phương pháp B** dùng [cấu hình QKS](../configs/meddialog/gatedef_t5_med_qks_features.yaml).

```bash
python3 train.py --config configs/meddialog/gatedef_t5_med_qks_features.yaml
```

Mặc định chạy 20 vòng theo cấu hình MedDialog gốc. Để chạy 15 vòng, thêm `--override training.global_rounds=15` vào cuối mỗi lệnh. Khi đổi seed, đặt thêm thư mục riêng bằng `--override paths.output_dir=/duong/dan/tuyet/doi` để giữ kết quả trước đó.

| Phương pháp | Thư mục lưu sau mỗi vòng |
|---|---|
| A | `outputs/meddialog/new_defense/gru_quantum_q/` |
| B | `outputs/meddialog/new_defense/qks_features/` |

Máy chạy cần môi trường Python của dự án, PennyLane, dữ liệu MedDialog và trọng số Flan-T5 Base. Chế độ đánh giá sinh văn bản dùng WordNet của NLTK. Trên máy đã kiểm tra, PennyLane là 0.43.1 và PyTorch là 2.11.0. Với `default.qubit`, mã chạy mạch trên CPU. GRU và T5 có thể dùng CUDA khi máy hỗ trợ.

## 2. Tác tử quan sát gì và quyết định gì?

Mỗi token có mã rời rạc. Khi T5 xử lý chuỗi token, các vector ẩn có giá trị thực. Bộ thu thập tính thống kê như độ lớn trung bình của vector theo token, độ phân tán, tín hiệu gradient và thay đổi tham số. Tác tử nhận quan sát đã chuẩn hóa theo cửa sổ huấn luyện. Mỗi cửa sổ thường chứa 5 lô, mỗi lô 4 mẫu. Một quyết định áp dụng cho máy khách đang được đánh giá. [Mã thu thập thống kê](../src/splitfed/defense/features.py) · [Bộ điều khiển](../src/splitfed/defense/controller.py)

```text
Hội thoại MedDialog → Flan-T5 → thống kê theo cửa sổ
                                        ↓
                          Lịch sử của từng máy khách
                                        ↓
                            Tác tử A hoặc tác tử B
                                        ↓
                         5 giá trị Q → quyết định
```

GRU nhận tối đa 8 cửa sổ và trả về 64 giá trị. Gọi D là số biến quan sát thực tế. Trong kiểm thử với D = 89, GRU đọc ma trận 8 × 89. Nhánh QKS loại 5 biến ngữ cảnh gồm pha, ba cờ biểu thị nhóm máy khách và điểm rủi ro trước đó. Khi đủ 5 biến, kích thước đầu vào QKS là 84. Có thể kiểm tra D bằng số cột bắt đầu bằng `obs_` trong `defense_trace.csv`.

| Chỉ số | Cột điểm | Hành động |
|---|---|---|
| 0 | `q_allow` | Cho phép |
| 1 | `q_forward_only` | Chỉ cho phép truyền xuôi |
| 2 | `q_audit` | Đưa vào diện kiểm tra |
| 3 | `q_quarantine` | Cách ly |
| 4 | `q_reset` | Đặt lại trạng thái máy khách |

Q ước lượng tổng phần thưởng tương lai có chiết khấu nếu tác tử chọn một hành động. Quyết định cuối cùng còn chịu ảnh hưởng của các luật an toàn, cơ chế thăm dò và bộ lọc theo độ bất định.

## 3. Phương pháp A · Tính trực tiếp Q sau GRU

Skolik, Jerbi và Dunjko dùng mạch có tham số để xấp xỉ hàm Q. Hình 1 mô tả mạch. Mục 3.1 và phương trình (10) nêu cách đưa giá trị thực vào góc quay. Mục 3.2 và phương trình (11)–(12) liên hệ từng hành động với một phép đo và một hệ số đầu ra học được. [Bài báo trên Quantum, tập 6, bài 720](https://quantum-journal.org/papers/q-2022-05-24-720/) · [Bản PDF, trang 7–9](https://arxiv.org/pdf/2103.15084#page=7)

```text
8 × D → LayerNorm → GRU 64 → chiếu tuyến tính 64 → 5
                                                      ↓
                              Mạch 5 qubit, mã hóa lại qua 3 lớp
                                                      ↓
                               5 kỳ vọng Z × 5 hệ số → 5 Q
```

1. Lớp chiếu học được chuyển trạng thái cuối của GRU thành vector u gồm 5 số.
2. Ở lớp ℓ, qubit i nhận góc quay RX bằng `atan(s[ℓ,i] × u[i])`. Tác tử học hệ số đầu vào s.
3. Các cổng RY và RZ xoay trạng thái. Các cổng CZ nối những qubit kề nhau thành vòng. Mỗi lớp nhận lại dữ liệu. Ở lớp cuối, mã lược bỏ RZ và CZ vì chúng giao hoán với mọi phép đo Z ở đầu ra. Kiểm thử đối chiếu với mạch đầy đủ đã xác nhận các kỳ vọng trùng nhau trong sai số số học.
4. Với hành động a, điểm cuối là **Q(h, a) = w[a] × ⟨Zₐ⟩**. Kỳ vọng Z nằm trong đoạn [−1, 1]. Hệ số w học được cho phép mở rộng thang điểm theo phần thưởng. Ví dụ minh họa, nếu ⟨Z₃⟩ = 0,6 và w[3] = 2 thì điểm cách ly là 1,2.

**Các lựa chọn cho MedDialog.** GRU cung cấp trạng thái lịch sử. Năm qubit tương ứng với năm hành động của bộ phòng thủ. Mạch có 25 góc RY/RZ, 15 hệ số đầu vào và 5 hệ số đầu ra. Adam dùng tốc độ học 0,0001 cho phần cổ điển, 0,0005 cho góc mạch và hệ số đầu vào, 0,0002 cho hệ số đầu ra. Sai số Q truyền gradient qua mạch trở về GRU.

Khi cập nhật Double DQN, mã gọi mạng chính trên trạng thái hiện tại, mạng chính trên trạng thái kế tiếp và mạng đích trên trạng thái kế tiếp. Mỗi lần gọi đều đánh giá mạch theo lô. Chỉ nhánh tính giá trị hiện tại cần gradient. [Hàm action_readout và lớp GRUQuantumQNetwork](../src/splitfed/defense/rl.py)

## 4. Phương pháp B · Trích đặc trưng bằng Quantum Kitchen Sinks

Wilson và cộng sự dùng nhiều phép chiếu ngẫu nhiên cố định để tạo đặc trưng cho bộ học cổ điển. Bài gốc nghiên cứu phân loại có giám sát. Phần áp dụng vào tác tử GRU và Double DQN là thiết kế của dự án. [Quantum Kitchen Sinks, Wilson và cộng sự](https://arxiv.org/abs/1806.08321) · [Phép chiếu, trang 3](https://arxiv.org/pdf/1806.08321#page=3) · [Mạch P4, Hình 6](https://arxiv.org/pdf/1806.08321#page=9)

```text
8 × D quan sát ──→ GRU ───────────────────────→ h (64) ──┐
                                                          ├─→ cộng → MLP → 5 Q
Cửa sổ mới nhất → bỏ ngữ cảnh → 8 mạch P4 → 32 số → Wz ─┘
```

1. Với vector hành vi x có d chiều, khởi tạo 8 bộ độc lập. Mỗi bộ tạo 4 góc theo `θₑ = Ωₑ x + βₑ`. Các phần tử Ω lấy từ phân phối chuẩn trung bình 0, phương sai 1/d. Các phần tử β lấy đều trong [0, 2π). Hệ thống lưu Ω và β vào checkpoint.
2. Mỗi bộ góc đi qua mạch P4 đúng thứ tự ở Hình 6. Bốn cổng RX mã hóa bốn góc. Bốn cổng CNOT lần lượt nối 0→2, 1→3, 0→1, 2→3. PennyLane xử lý 8 bộ trong cùng một lô.
3. Bài gốc thực nghiệm với một lần đo cho mỗi mạch và thảo luận cách lấy trung bình nhiều lần đo. Bản triển khai dùng trung bình lý tưởng của từng bit, **P(bit = 1) = (1 − ⟨Z⟩) / 2**. Do đó cùng đầu vào đã chuẩn hóa và cùng checkpoint cho cùng vector z có 8 × 4 = 32 phần tử. `qks_episodes` đếm số bộ chiếu trên mỗi cửa sổ.
4. Lớp tuyến tính W có 64 × 32 = 2.048 trọng số. Mạng tính **Q = MLP(h + Wz)**. W khởi tạo bằng 0 để mạng bắt đầu từ đầu ra GRU cổ điển. Sau đó sai số Q cập nhật W, GRU và MLP. Mạch và các phép chiếu vẫn cố định.
5. Mỗi cửa sổ mới được mã hóa một lần. Bộ nhớ lưu D + 32 giá trị cho mỗi quan sát. Khi lấy lại mẫu, cả mạng chính và mạng đích dùng chung đặc trưng đã lưu. Với D = 89, mỗi quan sát trong bộ nhớ dài 121 số. [Các lớp QuantumKitchenSinks, KitchenSinksQNetwork và hàm encode_observation](../src/splitfed/defense/rl.py)

Mạch P4 một lớp này có thể kiểm tra bằng công thức cổ điển. Đặt cᵢ = cos(θᵢ). Sau chuỗi CNOT, bốn kỳ vọng Z lần lượt là c₀, c₀c₁, c₀c₂ và c₀c₁c₂c₃. Bộ kiểm thử dùng công thức này để kiểm tra toàn bộ 32 giá trị. Vì có cách tính tương đương đơn giản, kết quả B cần được diễn giải theo chất lượng đặc trưng và chi phí thực đo.

## 5. Điều kiện thí nghiệm và cách đọc kết quả

Hai YAML kế thừa thiết lập [MedDialog của dự án](../configs/meddialog/gatedef_t5_med_mtba.yaml). Cùng dùng seed 42, chia IID rời nhau, 100 máy khách, 120 mẫu mỗi máy, 10 máy thuộc nhóm MTBA, 1 epoch cục bộ mỗi vòng. Tập huấn luyện giới hạn ở 12.000 mẫu, tập validation và test mỗi tập tối đa 1.000 mẫu. `deferred_round` cố định pha phát hiện cho tác tử rủi ro.

Cả hai dùng Double DQN với γ = 0,95, bộ nhớ ưu tiên 5.000 chuyển tiếp, lô RL 64, hàm mất mát Smooth L1 và cập nhật mềm mạng đích với τ = 0,01. Mạng chính chọn hành động tốt nhất ở trạng thái kế tiếp, mạng đích ước lượng giá trị của hành động đó. Phần thưởng của môi trường giả lập dựa vào nhãn máy khách, quyết định chấp nhận cập nhật, suy giảm trên tập kiểm tra neo và chi phí kiểm tra.

**Khi nào RL thực sự ra quyết định?** Cấu hình `hybrid` đợi ít nhất 1.000 chuyển tiếp trong bộ nhớ. Với 120 mẫu, mỗi lô 4 mẫu và cửa sổ 5 lô, mỗi máy khách có tối đa 6 cửa sổ mỗi vòng. Toàn bộ 100 máy tạo tối đa 600 cửa sổ trong một vòng. Vì vậy lúc chạy mới, vòng đầu dựa vào luật. Việc dừng sớm từng máy có thể kéo dài giai đoạn này.

| Kiểm tra | Cột và cách hiểu |
|---|---|
| Cấu hình đã chạy | Trong `config.resolved.json`, đọc `data.name` và `defense.risk_agent.network_type`. |
| Tác tử đã học | Trong `history.csv`, xem `risk_agent_replay_size` và `risk_agent_training_steps`. Số bước tăng xác nhận có cập nhật. |
| Nguồn quyết định | Trong `defense_trace.csv`, lọc `policy_source=recurrent_dqn` để xem quyết định qua tác tử, có thể gồm thăm dò. `robust_bootstrap` và `safety_shield` dùng điểm chỉ thị của luật. `uncertainty_gate` có thể thay hành động sau khi xem điểm Q. |
| Riêng A | Trong `history.csv`, `risk_agent_quantum_q_dim` bằng 5. Theo dõi `risk_agent_quantum_weight_norm` và `risk_agent_quantum_scale_norm` qua các vòng. |
| Riêng B | Có 32 cột từ `qfeat_qks_0_bit_0` tới `qfeat_qks_7_bit_3`. Trong `history.csv`, `risk_agent_quantum_feature_dim` bằng 32 và `risk_agent_feature_adapter_norm` cho biết độ lớn của W. |
| Phát hiện theo cửa sổ | `defense_f1`, `defense_fpr`, `defense_fnr`. Với YAML này, cách ly và đặt lại được tính là phát hiện. |
| Cập nhật cuối vòng | `defense_trusted_accepted_updates`, `defense_malicious_commit_rate`, `defense_benign_rejection_rate`. Kiểm tra cả tỷ lệ loại máy lành khi thấy tỷ lệ bỏ lọt thấp. |
| T5 và chi phí | Xem `val_loss`, `metric` khi `metric_name=token_accuracy`, `perplexity`, `round_wall_time_s` và `defense_stream_window_total`. Đo thêm thời gian toàn lệnh nếu tính cả đánh giá sinh văn bản. |

Ở đầu vào kiểm thử D = 89, số tham số học được của một mạng chính là 30.308 ở A và 36.471 ở B. Hai cấu hình so sánh hai kiến trúc hoàn chỉnh. Số tham số, kiểu đầu ra và lượng công việc mỗi vòng đều có thể ảnh hưởng đến chênh lệch. Để đánh giá riêng đóng góp của B, có thể đối chiếu cùng mô hình đã học với `zero_quantum=True` trên cùng lịch sử quan sát. Độ lớn W khác 0 chỉ xác nhận lớp kết hợp đã thay đổi.

## 6. Phạm vi kiểm chứng

Đã đọc dữ liệu MedDialog từ bộ nhớ đệm đúng phiên bản trong YAML, kiểm tra tokenizer, WordNet và nạp hai cấu hình. Đã chạy 14 kiểm thử CPU bằng lệnh sau.

```bash
python3 -m unittest discover -s tests -v
```

Bảy kiểm thử mới bao gồm tính tương đồng giữa hai cấu hình, kiểm tra kích thước, công thức Q trực tiếp và gradient về GRU, đối chiếu mạch đầy đủ, công thức P4 và việc dùng lại đặc trưng, cập nhật Double DQN và nạp checkpoint, cùng việc ghi quyết định qua bộ điều khiển. Bảy kiểm thử cũ cũng đạt. Các bước tối ưu trong kiểm thử sử dụng tensor tổng hợp. Máy kiểm tra không nhận CUDA nên phần chạy GPU và huấn luyện MedDialog đầu cuối vẫn cần được kiểm chứng khi chạy thực tế. [Bộ kiểm thử mới](../tests/test_meddialog_quantum_methods.py)

Sau mỗi vòng hoàn tất, chương trình ghi `history.csv`, `defense_trace.csv`, `config.resolved.json` và `checkpoint.pt`. Để tiếp tục một lượt bị ngắt, dùng đúng YAML của lượt đó, thêm `--override benchmark.enabled=false` và `--override defense.checkpoint_path=/duong/dan/tuyet/doi/checkpoint.pt`. Cấu hình giữ `checkpoint_mode=resume` và `load_model_state=true`. Chế độ tiếp tục này tắt phần đánh giá sinh văn bản do quy tắc khôi phục hiện tại của dự án. [Bộ kiểm tra cấu hình](../src/splitfed/config.py) · [Mã ghi kết quả](../src/splitfed/training/trainer.py)
