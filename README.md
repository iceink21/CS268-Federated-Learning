# Federated Learning บน CIFAR-10 — Flower + PyTorch (โปรเจกต์วิชา คต 268)

โปรเจกต์ Federated Learning (FL) ที่ทำงานได้จริง ต่อยอดจากตัวอย่าง `quickstart-pytorch` ของ [Flower](https://flower.ai) โดยเพิ่มการ implement FedAvg เขียนเองตั้งแต่ต้น (ไม่พึ่งไลบรารี), สคริปต์เทรน/พยากรณ์ที่รันแบบออฟไลน์ได้ และกลไก early stopping สร้างขึ้นสำหรับโปรเจกต์วิชา คต 268 (ปัญญาประดิษฐ์) — จำแนกภาพ CIFAR-10 ด้วยการจำลองเทรนหลายไคลเอนต์ โดยข้อมูลดิบไม่มีวันหลุดออกจาก "ไคลเอนต์" แต่ละราย

> **รายวิชา:** คต 268 — ปัญญาประดิษฐ์
> **หัวข้อ:** Federated Learning — การเรียนรู้แบบกระจายที่รักษาความเป็นส่วนตัว
> **โปรเจกต์ต้นทาง:** [`adap/flower` — quickstart-pytorch](https://github.com/adap/flower/tree/main/examples/quickstart-pytorch) (สัญญาอนุญาต Apache-2.0)

---

## สารบัญ

- [โปรเจกต์นี้ทำอะไร](#โปรเจกต์นี้ทำอะไร)
- [สองวิธีที่โปรเจกต์นี้รัน FL](#สองวิธีที่โปรเจกต์นี้รัน-fl)
- [โครงสร้างโปรเจกต์](#โครงสร้างโปรเจกต์)
- [สถาปัตยกรรมโมเดล](#สถาปัตยกรรมโมเดล)
- [การติดตั้ง](#การติดตั้ง)
- [วิธีใช้งาน](#วิธีใช้งาน)
  - [1. การจำลองแบบ Flower-native (`simulate.py`)](#1-การจำลองแบบ-flower-native-simulatepy)
  - [2. เดโมแบบ FedAvg เขียนเอง (`train.py` + `predict.py`)](#2-เดโมแบบ-fedavg-เขียนเอง-trainpy--predictpy)
  - [3. เดโมพยากรณ์แบบเต็ม (`predict_demo.py`)](#3-เดโมพยากรณ์แบบเต็ม-predict_demopy)
  - [4. สคริปต์อื่น ๆ](#4-สคริปต์อื่น-ๆ)
- [ผลการทดลอง](#ผลการทดลอง)
- [FedAvg ทำงานอย่างไรในโปรเจกต์นี้](#fedavg-ทำงานอย่างไรในโปรเจกต์นี้)
- [ปัญหาที่ต้องรู้ / ข้อควรระวัง](#ปัญหาที่ต้องรู้--ข้อควรระวัง)
- [สัญญาอนุญาต / แหล่งที่มา](#สัญญาอนุญาต--แหล่งที่มา)

---

## โปรเจกต์นี้ทำอะไร

Federated Learning คือการเทรนโมเดลกลางหนึ่งตัวโดยอาศัยข้อมูลจากไคลเอนต์หลายราย ซึ่งแต่ละรายถือข้อมูลส่วนตัวของตัวเอง โดยไม่มีไคลเอนต์คนไหนต้องอัปโหลดข้อมูลดิบออกไปเลย แต่ละรอบ (round) มีขั้นตอนดังนี้:

1. เซิร์ฟเวอร์ส่งน้ำหนักโมเดลกลางปัจจุบันไปยังไคลเอนต์กลุ่มหนึ่ง
2. ไคลเอนต์แต่ละรายเทรนโมเดลบนข้อมูลส่วนตัวของตัวเองไม่กี่ epoch
3. ไคลเอนต์ส่ง **เฉพาะน้ำหนักที่อัปเดตแล้ว** กลับมา (ไม่ส่งข้อมูลดิบ)
4. เซิร์ฟเวอร์เฉลี่ยน้ำหนักถ่วงตามจำนวนตัวอย่าง (**FedAvg** — Federated Averaging) เพื่อสร้างโมเดลกลางรอบถัดไป
5. ทำซ้ำ N รอบ พร้อมประเมินความแม่นยำของโมเดลกลางหลังแต่ละรอบ

โปรเจกต์นี้สาธิตขั้นตอนดังกล่าวด้วยสองวิธี — ดูรายละเอียดด้านล่าง

## สองวิธีที่โปรเจกต์นี้รัน FL

| | Flower-native (`simulate.py`) | FedAvg เขียนเอง ไม่พึ่งไลบรารี (`train.py` / `predict.py`) |
|---|---|---|
| ใช้ simulation engine ของ `flwr` | ใช้ (`_run_simulation`) | ไม่ใช้ — implement FedAvg เองทั้งหมด |
| เหตุผลที่มีสคริปต์นี้ | โชว์ว่าเดโมรันได้จริงบนเฟรมเวิร์ก Flower แบบ in-process (เลี่ยง `flwr run` ซึ่งค้างบน Python 3.13 — SuperNode ติดสถานะ `pending`) | สคริปต์ที่รันออฟไลน์ได้เต็มรูปแบบ พึ่งพาไลบรารีน้อย ผลลัพธ์ทำซ้ำได้ เหมาะกับเดโมสดในห้องเรียนที่ต้องโชว์ผลพยากรณ์ |
| จำนวนไคลเอนต์ | จำลอง SuperNode 5–10 ราย | จำลองไคลเอนต์ 5 ราย (แบ่งพาร์ทิชันในหน่วยความจำ) |
| จำนวนรอบ | 20 รอบ (ปรับได้ใน `pyproject.toml`) | ประมาณ 10–15 รอบ พร้อม early stopping |
| ผลลัพธ์ที่บันทึก | `fl_round_results.json`, `final_model.pt` | `fl_trained_model.pt`, `prediction_demo.png` |
| ความแม่นยำสูงสุดโดยทั่วไป | สถาปัตยกรรมเดียวกัน จัดการโดยเฟรมเวิร์ก | ประมาณ 50–60% (ใช้ข้อมูลย่อยขนาดเล็กต่อไคลเอนต์ ปรับให้รันจบใน 60–120 วินาทีสำหรับเดโมสด) |

ทั้งสองแนวทางเทรน **สถาปัตยกรรม `Net` เดียวกัน** (ดูด้านล่าง) บน CIFAR-10 จึงเทียบผลกันแบบตรงไปตรงมาได้

## โครงสร้างโปรเจกต์

```
CS268-Federated-Learning/
├── pytorchexample/            # Flower app (โค้ด server/client ที่ simulate.py เรียกใช้)
│   ├── __init__.py
│   ├── task.py                 # โมเดล (Net), การโหลดข้อมูล, ฟังก์ชัน train()/test()
│   ├── client_app.py           # Flower ClientApp: จัดการเทรน/ประเมินผลฝั่งไคลเอนต์
│   └── server_app.py           # Flower ServerApp: กลยุทธ์ FedAvg, early stopping, บันทึกผลลัพธ์
├── simulate.py                 # จุดเริ่มรัน: จำลอง Flower แบบ in-process (5 SuperNode)
├── simulate_quick.py           # เวอร์ชันเร็ว/เล็กกว่าของ simulate.py
├── train.py                    # เทรนด้วย FedAvg เขียนเอง (ไม่ import flwr)
├── predict.py                  # โหลด best_fl_model.pt แล้วรัน + แสดงผลพยากรณ์ (20 ภาพตัวอย่าง)
├── predict_demo.py             # เดโมพยากรณ์แบบเต็ม: full test-set accuracy + ทำนายภาพของคุณเอง
├── fl_demo.py                  # สคริปต์รวม train+predict ในไฟล์เดียว
├── fl_tiny.py / fl_fast.py / fl_long.py   # เวอร์ชันปรับขนาด/ความเร็วสำหรับทดลองไว ๆ
├── fl_cnn_simulate.py           # เวอร์ชันจำลองที่เน้น CNN
├── centralized_train.py        # เบสไลน์แบบไม่กระจาย (โมเดลเดียว เทรนข้อมูลเต็มชุด)
├── pyproject.toml              # dependencies + config ของ Flower app (จำนวนรอบ, LR, batch size, ...)
├── fl_round_results.json       # log accuracy/loss รายรอบ (รันแบบ Flower-native)
├── fl_demo_results.json        # log accuracy/loss รายรอบ (รันแบบ FedAvg เขียนเอง)
├── fl_cnn_results.json         # log รายรอบของเวอร์ชันจำลอง CNN
├── best_fl_model.pt            # โมเดลสำเร็จรูป ~91% บน full test set — ใช้โดย predict.py / predict_demo.py (มากับ repo)
├── demo_images/                # โฟลเดอร์ว่าง — วางภาพของคุณเองที่นี่สำหรับ predict_demo.py Part B
├── *.png                       # ภาพผลพยากรณ์/ตัวอย่างผลลัพธ์ที่บันทึกไว้
├── FL_CIFAR10_Train.ipynb       # โน้ตบุ๊กเวอร์ชันเทรน (ใช้กับ Colab ได้)
├── FL_Demo_Colab.ipynb          # โน้ตบุ๊กเวอร์ชันเดโมสด
├── colab_fl_demo.ipynb          # การทดลองหลักที่ใช้ในรายงาน (ดูรายละเอียดด้านล่าง)
└── LICENSE                      # Apache-2.0 (สืบทอดจาก adap/flower)
```

> **หมายเหตุ:** `final_model.pt` และ `fl_trained_model.pt` (เอาต์พุตของ `simulate.py`/`train.py`) ไม่ได้ commit ไว้ใน repo เพราะ regenerate ได้จากการรันสคริปต์ — มีแค่ `best_fl_model.pt` (โมเดลคุณภาพดีที่สุด ใช้ทำเดโมพยากรณ์) ที่ commit ไว้ให้ใช้ได้ทันทีโดยไม่ต้องเทรนเอง

## สถาปัตยกรรมโมเดล

`pytorchexample/task.py::Net` — CNN สไตล์ VGG ขนาดเล็ก เลือกใช้สถาปัตยกรรมนี้เพื่อให้ตรงกับเบสไลน์แบบ centralized ทำให้เทียบผล FL กับ centralized ได้อย่างเป็นธรรม:

```
Input (3×32×32)
 → ConvBlock(3→64)   [Conv-BN-ReLU ×2, MaxPool]   → 16×16
 → ConvBlock(64→128) [Conv-BN-ReLU ×2, MaxPool]   →  8×8
 → ConvBlock(128→256)[Conv-BN-ReLU ×2, MaxPool]   →  4×4
 → Flatten → Dropout(0.5) → Linear(4096→512) → ReLU
 → Dropout(0.5) → Linear(512→10)
```

เทรนด้วย SGD (momentum 0.9, weight decay 5e-4), ทำ normalization ด้วยค่า mean/std ของ CIFAR-10, และ augment ข้อมูลเทรนด้วย random crop + horizontal flip

## การติดตั้ง

**ความต้องการระบบ:** Python 3.9 ขึ้นไป (พัฒนา/ทดสอบบน 3.13.2), พื้นที่ดิสก์ประมาณ 1 GB, ต้องมีอินเทอร์เน็ตสำหรับดาวน์โหลด CIFAR-10 ครั้งแรก (หลังจากนั้นจะถูกแคชไว้ผ่าน HuggingFace `datasets`)

```bash
# สร้างและเปิดใช้งาน virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# ติดตั้ง dependencies
pip install -e .
```

`pyproject.toml` ระบุเวอร์ชันไว้ว่า: `flwr[simulation]>=1.28.0`, `flwr-datasets[vision]>=0.6.0`, `torch==2.8.0`, `torchvision==0.23.0`

## วิธีใช้งาน

### 1. การจำลองแบบ Flower-native (`simulate.py`)

รัน `ServerApp`/`ClientApp` ของ Flower จริง ๆ แบบ in-process โดยเรียก API ภายใน `_run_simulation()` ของ Flower โดยตรง — วิธีนี้เลี่ยงปัญหาของ `flwr run .` ที่ spawn SuperNode ไม่สำเร็จบน Python 3.13

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python simulate.py
```

- จำลองไคลเอนต์ 5 ราย (ตัวแปร `NUM_CLIENTS` ใน `simulate.py`) แบ่งพาร์ทิชัน CIFAR-10 แบบ IID
- จำนวนรอบ/LR/batch size ฯลฯ ปรับได้ใน `pyproject.toml` ส่วน `[tool.flwr.app.config]`
- มี early stopping (patience 3 รอบ, min delta 0.002) implement ไว้ใน `server_app.py`
- บันทึก `fl_round_results.json` (accuracy/loss รายรอบ) และ `final_model.pt` (น้ำหนักสุดท้าย)

### 2. เดโมแบบ FedAvg เขียนเอง (`train.py` + `predict.py`)

สคริปต์คู่หนึ่งที่รันออฟไลน์ได้เต็มรูปแบบ พึ่งพาไลบรารีน้อย เหมาะสำหรับสาธิตสด — FedAvg ถูก implement ขึ้นเองทั้งหมด (ไม่ import `flwr`) จึงไม่ขึ้นกับว่า simulation engine ของ Flower จะทำงานถูกต้องหรือไม่

```bash
source .venv/bin/activate
cd CS268-Federated-Learning

# ขั้นที่ 1: เทรนไคลเอนต์จำลอง 5 ราย เฉลี่ยน้ำหนักทุกรอบ แล้วบันทึกโมเดล
python train.py
# → พิมพ์ accuracy ของโมเดลกลางรายรอบ บันทึกไฟล์ fl_trained_model.pt

# ขั้นที่ 2: พยากรณ์บนภาพทดสอบที่ไม่เคยเห็น โดยใช้โมเดลสำเร็จรูปที่มากับ repo
python predict.py
# → พิมพ์ตารางเปรียบเทียบค่าพยากรณ์กับค่าจริง บันทึกภาพ prediction_demo.png
```

> **ข้อควรรู้ (สำคัญ):** `predict.py` โหลด **`best_fl_model.pt`** (โมเดลสำเร็จรูป ~91% ที่มากับ repo) เป็นค่าเริ่มต้นเสมอ — **ไม่ได้** โหลด `fl_trained_model.pt` ที่ `train.py` เพิ่งบันทึกไว้ในขั้นที่ 1 โดยอัตโนมัติ ถ้าอยากดูผลพยากรณ์จากโมเดลที่คุณเทรนเองในขั้นที่ 1 (accuracy ~50–60%) ให้แก้ตัวแปร `MODEL_IN` ใน `predict.py` ให้ชี้ไปที่ `fl_trained_model.pt` แทน

ข้อควรรู้อื่น ๆ:
- ตั้งค่า `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1` ก่อน import `datasets` เสมอ ดังนั้นเมื่อ CIFAR-10 ถูกแคชไว้แล้ว ทั้งสองสคริปต์รันได้โดย **ไม่ต้องใช้อินเทอร์เน็ตเลย** — ปลอดภัยสำหรับการนำเสนอสด
- เลือกอุปกรณ์อัตโนมัติ: MPS (Apple Silicon) > CUDA > CPU
- ทุกอย่าง seed ไว้แล้ว เพื่อให้ accuracy ไต่ขึ้นแบบเดิมทุกครั้งที่รัน
- `train.py` เป็นเดโม **ขนาดย่อ** (ใช้ข้อมูลย่อยขนาดเล็กต่อไคลเอนต์ ปรับให้รันจบใน 60–120 วินาที) จึงได้ accuracy สูงสุดประมาณ 50–60% — เป้าหมายคือสาธิตกลไกการทำงาน ไม่ใช่ตัวเลขหลักของรายงาน (ดูหัวข้อผลการทดลอง)

### 3. เดโมพยากรณ์แบบเต็ม (`predict_demo.py`)

เมนูแบบโต้ตอบที่ใช้ `best_fl_model.pt` (ตัวเดียวกับที่ `predict.py` ใช้) มาโชว์ผลได้ 2 แบบ:

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python predict_demo.py          # เปิดเมนูให้เลือก
python predict_demo.py 3        # หรือข้ามเมนู สั่งรันโหมดที่ต้องการเลย (1=A, 2=B, 3=ทั้งคู่, 4=สุ่มตัวอย่าง)
```

- **Part A** — วัด accuracy จริงบน CIFAR-10 test set เต็มชุด 10,000 ภาพ พร้อมสรุปแยกตามคลาส (ตัวเลข ~91% ที่เห็นในรายงาน)
- **Part B** — พยากรณ์ภาพของคุณเอง: วางไฟล์ `.jpg`/`.png` ลงในโฟลเดอร์ `demo_images/` (อยู่ข้าง ๆ สคริปต์ ในนี้ commit ไว้เป็นโฟลเดอร์ว่าง) แล้วรันใหม่ — ถ้าโฟลเดอร์ว่างจะข้ามให้เองพร้อมคำแนะนำ

### 4. สคริปต์อื่น ๆ

| สคริปต์ | หน้าที่ |
|---|---|
| `centralized_train.py` | เบสไลน์แบบไม่กระจาย: เทรนโมเดลเดียวบนข้อมูลเต็มชุด เพื่อเทียบกับ FL |
| `fl_demo.py` | รวมขั้นตอน train+predict ไว้ในสคริปต์เดียว |
| `fl_tiny.py`, `fl_fast.py`, `fl_long.py` | เวอร์ชันเล็ก/เร็ว/ยาว สำหรับทดลองไว ๆ ระหว่างพัฒนา |
| `fl_cnn_simulate.py` | จุดเริ่มรันจำลองแบบทางเลือกที่เน้น CNN (สร้าง `fl_cnn_results.json`) |
| `simulate_quick.py` | เวอร์ชันลดจำนวนรอบของ `simulate.py` สำหรับ smoke-test แบบเร็ว |
| `FL_CIFAR10_Train.ipynb`, `FL_Demo_Colab.ipynb` | เวอร์ชันโน้ตบุ๊กสำหรับรันบน Google Colab |

## ผลการทดลอง

**ผลรันเดโมสดแบบ FedAvg เขียนเอง** (`train.py`, ข้อมูลย่อยขนาดเล็ก, ไคลเอนต์ 5 ราย) — `fl_demo_results.json`:

| รอบ | Accuracy | Loss |
|---|---|---|
| 0 (เริ่มต้น) | 8.25% | — |
| 1 | 23.7% | 2.105 |
| 5 | 41.2% | 1.744 |
| 10 | 49.5% | 1.549 |

**ผลรันการจำลองแบบ Flower-native** (`simulate.py`, SuperNode 10 ราย) — `fl_round_results.json`:

| รอบ | Accuracy | Loss |
|---|---|---|
| 0 (เริ่มต้น) | 10.14% | 2.430 |
| 1 | 21.43% | 2.234 |
| 2 | 46.74% | — |

> **ตัวเลขหลักของรายงาน (accuracy 91.18%) มาจากการทดลองแยกต่างหากที่ใหญ่กว่า** — `colab_fl_demo.ipynb` — รันบน Google Colab โดยใช้พาร์ทิชัน CIFAR-10 ขนาดเต็ม (ไม่ใช่ข้อมูลย่อยที่ใช้ในเดโมสดในห้องเรียน) ไคลเอนต์ IID 5 ราย, 2 local epoch ต่อรอบ, LR 0.05, early-stopped ที่รอบ 64 (accuracy ดีที่สุดที่รอบ 57) โน้ตบุ๊กนี้ implement FedAvg เองด้วยเหตุผลเดียวกับ `train.py`: backend การจำลองแบบ Ray ของ Flower ทำงานไม่เสถียรบน Colab ในช่วงเวลานั้น เบสไลน์แบบ centralized (ไม่กระจาย) สำหรับเทียบผลอยู่ที่ประมาณ ~90% (โมเดลสไตล์ ResNet/VGG, early-stopped ที่ epoch 41)
>
> สรุปคือ: `simulate.py` / `train.py` ในโปรเจกต์นี้ใช้พิสูจน์ว่า **กลไก** ทำงานได้จริงตั้งแต่ต้นจนจบ ทั้งบน Flower API จริงและ FedAvg ที่เขียนเอง ส่วน `colab_fl_demo.ipynb` คือ **การทดลองขนาดเต็ม** ที่เป็นที่มาของตัวเลขในรายงาน

## FedAvg ทำงานอย่างไรในโปรเจกต์นี้

ในแต่ละรอบ สำหรับไคลเอนต์แต่ละราย (จากทั้งหมด `K` ราย):

1. ไคลเอนต์รับน้ำหนักโมเดลกลางปัจจุบัน `w_t`
2. ไคลเอนต์เทรนบนข้อมูลส่วนตัวของตัวเองเป็นเวลา `E` epoch → ได้น้ำหนัก `w_t^k`
3. เซิร์ฟเวอร์คำนวณค่าเฉลี่ยถ่วงน้ำหนัก:

```
w_(t+1) = Σ_k ( n_k / n ) * w_t^k
```

โดย `n_k` คือจำนวนตัวอย่างเทรนของไคลเอนต์ `k` และ `n = Σ_k n_k` นี่คือสิ่งที่ `strategy.FedAvg` ทำใน `server_app.py` (ผ่าน `fraction_evaluate` และค่า `num-examples` ต่อไคลเอนต์ใน metric record) และเป็นสิ่งเดียวกับที่ลูป averaging ที่เขียนเองใน `train.py` ทำอย่างชัดเจนโดยไม่พึ่ง Flower เลย

## ปัญหาที่ต้องรู้ / ข้อควรระวัง

- **`flwr run .` ใช้ไม่ได้บน Python 3.13** ในสภาพแวดล้อมนี้ — SuperNode จะติดสถานะ `pending` ค้างและไม่ทำงานเลย ให้ใช้การเรียก `_run_simulation()` แบบ in-process ใน `simulate.py` แทน — นี่เป็นวิธีแก้ปัญหาที่ตั้งใจ ไม่ใช่บั๊กของโค้ดในโปรเจกต์นี้
- **ผลลัพธ์ FL สองชุดตั้งใจให้ต่างกัน** (เดโมย่อ vs. การทดลองบน Colab) — อย่าสับสนระหว่าง `fl_demo_results.json` / `fl_round_results.json` (กลไกของเดโม accuracy ต่ำ) กับตัวเลข 91.18% ของรายงาน (`colab_fl_demo.ipynb` การทดลองขนาดเต็ม) ดูหัวข้อ [ผลการทดลอง](#ผลการทดลอง)
- การรันสคริปต์ใด ๆ ครั้งแรกจะดาวน์โหลด CIFAR-10 ผ่าน HuggingFace `datasets`/`flwr-datasets` แล้วแคชไว้ในเครื่อง — การรันครั้งต่อไป (โดยมีตัวแปรสภาพแวดล้อม `HF_*_OFFLINE=1` ที่ตั้งไว้ใน `train.py`/`predict.py`) จะทำงานแบบออฟไลน์เต็มรูปแบบ
- GPU เป็นตัวเลือกเสริม สคริปต์ตรวจจับ MPS/CUDA/CPU อัตโนมัติและ fallback ให้เองถ้าไม่มี

## สัญญาอนุญาต / แหล่งที่มา

โปรเจกต์ต้นทาง (`pytorchexample/` และโครงสร้าง `README.md` เดิม) ดัดแปลงมาจากตัวอย่าง `quickstart-pytorch` ของ [`adap/flower`](https://github.com/adap/flower) ซึ่งอยู่ภายใต้สัญญาอนุญาต Apache-2.0 (ดูไฟล์ `LICENSE`) สคริปต์เทรนทั้งหมด, การ implement FedAvg เขียนเอง, early stopping, การโหลดข้อมูลแบบออฟไลน์ปลอดภัย, และเครื่องมือพยากรณ์/แสดงผลในโปรเจกต์นี้ เขียนต่อยอดจากฐานดังกล่าวสำหรับงานในวิชา
