# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phan Trần Mạnh Cường
- MSSV: 2A202603810
- Repo: [K5-L3B-Track3-Day18-PhanTranManhCuong-2A202603810-MemorySystems4Agent](https://github.com/Cuongngucuteee/K5-L3B-Track3-Day18-PhanTranManhCuong-2A202603810-MemorySystems4Agent)
- Commit code đã chạy: chưa commit; các log được tạo từ working tree. `fab9df1` là HEAD trước các thay đổi.
- Môi trường: Python 3.13.12, macOS 26.3.1 arm64; chạy core offline.
- Lệnh kiểm chứng: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q`, `python lab/src/benchmark.py`.

Các lệnh riêng và log tương ứng nằm trong `lab/results/`. Hai lần chạy benchmark dùng thư mục state tạm mới cho từng suite và cho output giống hệt nhau.

## Thiết kế CP1–CP3

Estimator dùng chung trả về `ceil(len(text.strip()) / 4)`, hoặc 0 cho chuỗi rỗng. Đây là ước lượng theo ký tự, không phải bộ đếm tokenizer của một model.

`UserProfileStore` ghi Markdown riêng ở `state/profiles/<user_id>/User.md`. ID có dấu phân cách đường dẫn hoặc ký tự điều khiển bị từ chối; mỗi hồ sơ được đọc lại từ file nên tồn tại qua lần tạo agent mới. Các field có cấu trúc gồm tên, nơi ở, nghề, style, mối quan tâm, đồ uống, món ăn và thú cưng. Khi có correction rõ ràng, field đơn trị được thay bằng giá trị mới. Câu hỏi, nơi họp và câu đùa bị bỏ qua.

`CompactMemoryManager` giữ các message gần nhất nguyên văn. Khi vượt ngưỡng và có lịch sử cũ, phần cũ được chuyển vào summary, counter tăng theo thread. Summary kế thừa fact từ summary trước, giữ các field ổn định và tối đa ba mẩu ngữ cảnh ngắn; cách này giảm prompt load nhưng không bảo toàn từng chi tiết dài.

Baseline lưu message và counter trong thread hiện tại; thread mới không đọc hồ sơ hoặc lịch sử cũ. Advanced ghi fact vào `User.md`, sau đó tính prompt từ hồ sơ, summary và recent messages trước khi trả lời. User/thread được namespace riêng. Cả hai agent chạy offline xác định. Token hội thoại cộng user và assistant một lần; prompt token cộng context được xử lý ở từng lượt.

## Hai bảng benchmark CP4

### Standard — 10 cuộc hội thoại, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2668 | 14201 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2948 | 33633 | 1.00 | 5.00 | 995 | 0 |

### Long-Context Stress — 1 cuộc hội thoại, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2733 | 23026 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2809 | 10692 | 1.00 | 5.00 | 974 | 15 |

Recall chuẩn hóa NFC và `casefold()`: không tìm thấy chuỗi kỳ vọng được 0, tìm thấy một phần được 0.5, đủ tất cả được 1; danh sách kỳ vọng rỗng được 0. Response quality là heuristic trung bình trên các câu trả lời recall: câu rỗng được 0, câu khác được `1 + 4 × recall_points` (tối đa 5). Nó đo mức khớp chuỗi, không đánh giá ngữ nghĩa của LLM thật.

`Agent tokens only` cộng token của user và assistant trong cả lượt huấn luyện lẫn recall. `Prompt tokens processed` cộng ước lượng của profile, summary và message thực sự có ở mỗi lượt; current user message được tính đúng một lần. `Memory growth` là tổng byte hồ sơ cuối suite trừ đầu suite. `Compactions` cộng mọi training/recall thread. `expected_contains` chỉ được dùng ở scorer.

## Phân tích và test CP5

Ở Standard, Advanced xử lý 33,633 prompt token so với 14,201 của Baseline. Các cuộc hội thoại này chưa vượt ngưỡng compact, nên chi phí đọc lại hồ sơ qua từng lượt lớn hơn. Trong Stress, Advanced xử lý 10,692 prompt token so với 23,026 của Baseline, giảm khoảng 53.6%; 15 lần compact giúp giới hạn lịch sử được giữ trong prompt. Agent token count của Advanced nhỉnh hơn do câu trả lời recall có thêm field hồ sơ. Hồ sơ tăng 995 byte ở Standard và 974 byte ở Stress; Baseline không tạo persistent file.

Bốn test cá nhân kiểm tra CRUD/edit một lần của `User.md`, summary/recent và trigger compact, recall qua instance mới cùng việc Baseline quên ở thread mới, và prompt load trên hội thoại dài. Autograder cũng kiểm tra correction, nhiễu, tách user/thread, counter và giao thức benchmark. Trong lúc kiểm tra, câu hỏi gián tiếp “đồ uống yêu thích là gì” từng bị hiểu nhầm thành giá trị hồ sơ “gì”, và câu phủ định về nghề cũ có thể ghi đè nghề mới. Bộ nhận diện hiện bỏ câu hỏi/ý phủ định đó; toàn suite sau sửa pass.

Giới hạn: danh sách địa danh hữu hạn và trích fact bằng luật heuristic; cách diễn đạt lạ có thể không được nhận diện. Summary ưu tiên fact hồ sơ nên có thể bỏ số liệu hay chi tiết lịch sử cũ. So khớp chuỗi có thể cho điểm dù câu trả lời sai ngữ nghĩa, và estimator ký tự không phản ánh token/chi phí API thực tế. Không triển khai confidence threshold, memory decay hoặc live provider.

Log: [pytest-core.txt](../../lab/results/pytest-core.txt), [pytest-student.txt](../../lab/results/pytest-student.txt), [benchmark.txt](../../lab/results/benchmark.txt). Kết quả cuối: 27 test autograder pass, 4 test cá nhân pass, toàn suite 51 test pass; FROZEN khớp 39/39 file. Hai benchmark liên tiếp trên state sạch cho output giống nhau.

## Bonus và tự đánh giá

- Bonus: không thực hiện; 0/10.
- Tự đánh giá phần core: 100/100 theo các hành vi CP1–CP5 đã có test và log. Cần tự rà lại code và có thể giải thích từng phần trước khi nộp.

## AI, tài liệu tham khảo và khó khăn

ChatGPT/Codex hỗ trợ triển khai các module, hoàn thiện test cá nhân, phân tích lỗi và biên soạn báo cáo. Các lệnh test và benchmark được chạy trong môi trường local nêu trên; số liệu trong báo cáo lấy từ log vừa tạo. Tài liệu dùng để đối chiếu gồm README, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md` và test cố định trong repo. Không dùng dịch vụ/API live.

Trước khi nộp, cần kiểm tra lại nội dung báo cáo và commit các thay đổi nếu muốn báo cáo gắn với một commit cụ thể.
