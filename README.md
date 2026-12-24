# Nhận diện cảm xúc từ EEG và chuyển động mắt trên SEED-VII

Project phân loại 7 cảm xúc (Happy, Sad, Neutral, Disgust, Fear, Surprise, Anger) từ đặc trưng EEG và chuyển động mắt của bộ dữ liệu SEED-VII. Có hai model:

- **RIT** (Regional-spectral and Intensity-aware Transformer): mở rộng MAET bằng nhánh mã hóa EEG theo vùng da đầu và nhánh hồi quy cường độ cảm xúc.
- **MAET**: Transformer đa phương thức, dùng làm model đối chứng.

## Cài đặt

Cần Python 3.12. Nên có GPU, nếu không code sẽ tự chạy bằng CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r eeg/eeg_refactor/requirements.txt
```

## Dữ liệu

```text
data/seed-vii/
├── SEED-VII/
│   ├── eeg_features/                        # 1.mat ... 20.mat
│   ├── continuous_labels/                   # 1.mat ... 20.mat, cường độ cảm xúc
│   └── emotion_label_and_stimuli_order.xlsx # nhãn cảm xúc của 80 video
└── EYE_features/
    └── EYE_features/                        # 1.mat ... 20.mat
```

Mỗi file `.mat` ứng với một người, gồm 80 video. Mỗi đoạn 4 giây có đặc trưng EEG 62 kênh × 5 dải tần và 33 đặc trưng mắt.

SEED-VII có giấy phép riêng. Không phát tán lại dữ liệu, người dùng cần tự xin quyền từ nhóm tác giả của bộ dữ liệu.

## Cách chạy

```bash
cd eeg/eeg_refactor
```

Chạy thử nhanh (1 fold, 2 epoch):

```bash
python run.py --model rit --max-folds 1 --epochs 2 \
    --study-type screening --screening-subset-name smoke --disable-mlflow
```

Chạy đầy đủ:

```bash
# Trong từng chủ thể: 20 người x 4 fold = 80 fold
python run.py --model rit --split-mode within --disable-mlflow

# Giữa các chủ thể: mỗi lần giữ lại một người để kiểm tra, 20 fold
python run.py --model rit --split-mode cross --disable-mlflow
```

Đổi `--model rit` thành `--model maet` để chạy model đối chứng. Xem mọi tham số bằng `python run.py --help`.

Nếu bỏ `--disable-mlflow`, kết quả và checkpoint sẽ được gửi lên server MLflow khai báo ở `MLFLOW_TRACKING_URI` trong `eeg_pipeline/config.py`. Có thể đổi server bằng `--tracking-uri`.

Kết quả được lưu trong `output/<model>/<tên thí nghiệm>/`, gồm bảng CSV, confusion matrix, báo cáo PDF và checkpoint `best_model.pt` của từng fold.

## Cấu trúc code

```text
eeg/eeg_refactor/
├── run.py                  # đọc tham số dòng lệnh và bắt đầu thí nghiệm
├── requirements.txt
└── eeg_pipeline/
    ├── config.py           # đường dẫn và siêu tham số
    ├── runner.py           # điều phối toàn bộ thí nghiệm
    ├── phase1_input.py     # nạp dữ liệu, gán nhãn, chia fold, chuẩn hóa
    ├── phase2_train.py     # vòng lặp huấn luyện
    ├── phase3_evaluate.py  # dự đoán và tính độ đo
    ├── reporting.py        # tổng hợp kết quả và xuất PDF
    ├── tracking.py         # ghi log lên MLflow
    ├── progress.py         # trạng thái của lần chạy
    ├── ablation.py         # thí nghiệm bỏ từng thành phần của RIT
    ├── cross_batch.py      # chạy cross cho các model đã chạy đủ 80 fold within
    ├── common.py           # hàm dùng chung
    └── models/
        ├── rit.py
        └── maet.py
```
