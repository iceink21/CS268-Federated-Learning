# Federated Learning บน CIFAR-10 — Flower + PyTorch

โปรเจกต์นี้ทำส่ง วิชา คต 268 ปัญญาประดิษฐ์ ครับ หัวข้อคือ Federated Learning (FL) — เทรนโมเดลจากหลายเครื่องพร้อมกันโดยที่ข้อมูลดิบไม่ต้องหลุดออกจากเครื่องไหนเลย

จุดเริ่มต้นคือตัวอย่าง `quickstart-pytorch` ของ [Flower](https://flower.ai) แต่ผมเอามาปรับต่อพอสมควร — implement FedAvg บน Flower framework โดยตรง มีสคริปต์พยากรณ์ที่รันแบบออฟไลน์ได้ และกลไก early stopping เพื่อเอาไปโชว์สดในห้องได้โดยไม่ต้องพึ่งเน็ตกลางคาบ

> **รายวิชา:** คต 268 — ปัญญาประดิษฐ์
> **หัวข้อ:** Federated Learning — การเรียนรู้แบบกระจายที่รักษาความเป็นส่วนตัว
> **โปรเจกต์ต้นทาง:** [`adap/flower` — quickstart-pytorch](https://github.com/adap/flower/tree/main/examples/quickstart-pytorch) (Apache-2.0)

---

## สารบัญ

- [โปรเจกต์นี้ทำอะไร](#โปรเจกต์นี้ทำอะไร)
- [โครงสร้างโปรเจกต์](#โครงสร้างโปรเจกต์)
- [สถาปัตยกรรมโมเดล](#สถาปัตยกรรมโมเดล)
- [ภาพรวมโค้ดฝั่ง Federated](#ภาพรวมโค้ดฝั่ง-federated)
- [การติดตั้ง](#การติดตั้ง)
- [วิธีใช้งาน](#วิธีใช้งาน)
- [ผลการทดลอง](#ผลการทดลอง)
- [FedAvg ทำงานยังไง](#fedavg-ทำงานยังไง)
- [เรื่องที่อยากเตือนไว้ก่อน](#เรื่องที่อยากเตือนไว้ก่อน)
- [เครดิต](#เครดิต)

---

## โปรเจกต์นี้ทำอะไร

ไอเดียของ Federated Learning คือ แทนที่จะเอาข้อมูลทุกคนมารวมไว้ที่เดียวแล้วเทรน เราส่ง "โมเดล" ไปหาข้อมูลแทน แต่ละไคลเอนต์ (ในที่นี้คือจำลองขึ้นมา ไม่ใช่เครื่องจริง) เทรนบนข้อมูลของตัวเอง แล้วส่งกลับมาแค่ "น้ำหนักที่เปลี่ยนไป" ไม่ใช่ข้อมูลดิบ

คร่าว ๆ ต่อรอบคือ:

1. เซิร์ฟเวอร์ส่งน้ำหนักโมเดลปัจจุบันไปให้ไคลเอนต์
2. ไคลเอนต์เทรนไม่กี่ epoch บนข้อมูลของตัวเอง
3. ส่งน้ำหนักที่อัปเดตแล้วกลับมา (ข้อมูลดิบไม่ไปไหน)
4. เซิร์ฟเวอร์เฉลี่ยน้ำหนักถ่วงตามจำนวนตัวอย่างของแต่ละคน (นี่แหละ FedAvg)
5. ทำซ้ำจนกว่าจะพอใจ หรือ early stop

เส้นทางเดโมในรีโปนี้คือ `simulate.py` ที่ใช้ Flower framework จริง ๆ เอา `ClientApp`/`ServerApp` กับ strategy `FedAvg` มาผูกกันแล้วรันในหน่วยความจำ ไว้โชว์สดในห้องให้เห็นว่ากลไก FL ทำงานได้จริง

## โครงสร้างโปรเจกต์

```
CS268-Federated-Learning/
├── pytorchexample/            # โค้ด Flower app จริง ๆ (simulate.py เรียกใช้)
│   ├── __init__.py
│   ├── task.py                 # นิยามโมเดล + โหลดข้อมูล + train()/test()
│   ├── client_app.py           # ฝั่งไคลเอนต์: เทรน/ประเมินผล
│   └── server_app.py           # ฝั่งเซิร์ฟเวอร์: FedAvg, early stopping, เซฟผลลัพธ์
├── simulate.py                 # รันเดโมแบบ Flower จริง (in-process)
├── simulate_quick.py           # เวอร์ชันย่อของ simulate.py
├── predict.py                  # โหลด best_fl_model.pt มาทดสอบ (โชว์ 20 ภาพ)
├── predict_demo.py             # เดโมพยากรณ์เต็มรูปแบบ มีเมนูให้เลือก
├── centralized_train.py        # เบสไลน์แบบเทรนรวมศูนย์ ไว้เทียบกับ FL
├── pyproject.toml              # dependencies + config
├── fl_round_results.json       # log ผลรัน Flower-native
├── best_fl_model.pt            # โมเดลที่เทรนไว้แล้ว ~91% — มากับ repo เลย ไม่ต้องเทรนใหม่
├── demo_images/                # โฟลเดอร์ว่าง เอาไว้วางรูปของคุณเองมาลองทาย
├── *.png                       # ภาพผลพยากรณ์ที่เก็บไว้ดูย้อนหลัง
└── LICENSE                      # Apache-2.0 สืบทอดจาก adap/flower
```

`final_model.pt` ผมไม่ commit ไว้ในนี้ เพราะรัน `simulate.py` ก็ได้กลับมาเอง — เก็บแต่ `best_fl_model.pt` ที่เป็นตัวจริงที่ใช้เดโม จะได้ลองรันได้ทันทีไม่ต้องรอเทรนนาน ๆ

## สถาปัตยกรรมโมเดล

`pytorchexample/task.py::Net` เป็น CNN สไตล์ VGG เล็ก ๆ ที่ตั้งใจเลือกให้เหมือนกับเบสไลน์ centralized เพื่อให้เทียบผลกันได้แบบยุติธรรม ไม่ใช่เอาโมเดลคนละขนาดมาเทียบกัน:

```
Input (3×32×32)
 → ConvBlock(3→64)   [Conv-BN-ReLU ×2, MaxPool]   → 16×16
 → ConvBlock(64→128) [Conv-BN-ReLU ×2, MaxPool]   →  8×8
 → ConvBlock(128→256)[Conv-BN-ReLU ×2, MaxPool]   →  4×4
 → Flatten → Dropout(0.5) → Linear(4096→512) → ReLU
 → Dropout(0.5) → Linear(512→10)
```

เทรนด้วย SGD (momentum 0.9, weight decay 5e-4) + normalize ตาม mean/std ของ CIFAR-10 + augment ด้วย random crop กับ horizontal flip ตอนเทรน

## ภาพรวมโค้ดฝั่ง Federated

เกริ่นก่อนว่า Flower (`flwr`) คืออะไร — เป็นเฟรมเวิร์ก open-source สำหรับทำ Federated Learning โดยเฉพาะ ไม่ผูกกับ ML library ตัวไหนตัวหนึ่ง จะเอาไปใช้กับ PyTorch, TensorFlow, JAX หรือ scikit-learn ก็ได้หมด สถาปัตยกรรมหลักแบ่งเป็นสองฝั่ง — `ServerApp` (คุมรอบการเทรน คอยรับน้ำหนักมาเฉลี่ย) กับ `ClientApp` (เทรนบนข้อมูลของตัวเอง) ซึ่งตรงกับ `server_app.py`/`client_app.py` ในโปรเจกต์นี้เป๊ะ ๆ ส่วนวิธีเฉลี่ยน้ำหนักก็แยกเป็น abstraction ต่างหากเรียกว่า `Strategy` — ในนี้ใช้ `FedAvg` ที่ Flower มีให้พร้อมใช้เลย (ผ่าน `strategy.FedAvg` ใน `server_app.py`) และ Flower รองรับทั้งโหมดจำลอง (หลายไคลเอนต์บนเครื่องเดียว อย่างที่โปรเจกต์นี้ใช้ผ่าน `_run_simulation()`) กับโหมดจริงที่กระจายไปหลายเครื่อง

ไล่คร่าว ๆ ว่าไฟล์ไหนทำหน้าที่อะไร:

| ไฟล์ | หน้าที่ |
|---|---|
| `pytorchexample/task.py` | นิยาม `Net` (โมเดล) + โหลด/แบ่งข้อมูล CIFAR-10 ให้แต่ละไคลเอนต์ + ฟังก์ชัน `train()`/`test()` ที่ทั้งฝั่งไคลเอนต์และเซิร์ฟเวอร์เรียกใช้ร่วมกัน |
| `pytorchexample/client_app.py` | `ClientApp` ของ Flower — นิยามว่าไคลเอนต์แต่ละตัวทำอะไรต่อรอบ: รับน้ำหนักจากเซิร์ฟเวอร์ → เทรนบนข้อมูลตัวเอง (`task.train()`) → ส่งน้ำหนักใหม่ + จำนวนตัวอย่าง (`num-examples`) กลับไป |
| `pytorchexample/server_app.py` | `ServerApp` ของ Flower — ตั้ง strategy เป็น `FedAvg`, รวบรวม/เฉลี่ยน้ำหนักจากทุกไคลเอนต์, เช็ก early stopping, เซฟผลลัพธ์ + โมเดลสุดท้าย |
| `simulate.py` | ตัวประกอบร่าง — เอา `ClientApp`/`ServerApp` ข้างบนมาผูกกันแล้วเรียก `_run_simulation()` ของ Flower ตรง ๆ (in-process, ไม่ผ่าน `flwr run`) |

พูดง่าย ๆ คือ `task.py` เป็นแกนกลาง ส่วน `client_app.py`/`server_app.py`/`simulate.py` คือชั้นที่พึ่ง Flower framework จริง ๆ

## การติดตั้ง

ต้องมี Python 3.9 ขึ้นไป (ผมใช้ 3.13.2 ตอนทำ), พื้นที่ว่างสักหน่อย (~1 GB) และเน็ตสำหรับดาวน์โหลด CIFAR-10 ครั้งแรก — หลังจากนั้นมันแคชไว้แล้วไม่ต้องต่อเน็ตอีก

```bash
# สร้างและเปิด virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# ติดตั้ง dependencies
pip install -e .
```

เวอร์ชันหลัก ๆ ที่ผูกไว้ใน `pyproject.toml`: `flwr[simulation]>=1.28.0`, `flwr-datasets[vision]>=0.6.0`, `torch==2.8.0`, `torchvision==0.23.0`

## วิธีใช้งาน

### 1. รันเดโม FL แบบ Flower จริง (`simulate.py`)

ตัวนี้เรียก `_run_simulation()` ของ Flower ตรง ๆ แบบ in-process แทนที่จะใช้ `flwr run .` (ซึ่งใช้ไม่ได้บน Python 3.13 ที่ผมใช้ — SuperNode ค้างที่ `pending` ไม่ขยับ ลองแก้อยู่นานพอสมควรก็เลยข้ามไปทางนี้แทน)

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python simulate.py
```

จำลอง 5 ไคลเอนต์ (ปรับได้ที่ `NUM_CLIENTS` ใน `simulate.py`), ค่าเริ่มต้นตอนนี้คือ max 100 รอบ, batch size 128 ปรับใน `pyproject.toml` ส่วน `[tool.flwr.app.config]` ได้เลย มี early stopping ที่หยุดจริง (patience 7 รอบ, min_delta 0.001 — เลขเดียวกับ config ของ FedAvg ในรายงาน) รันจบแล้วได้ `fl_round_results.json` กับ `final_model.pt`. เดิมตั้งไว้แค่ 20 รอบ/batch 64 เพื่อให้จบไวสำหรับโชว์สดในห้อง ถ้าจะโชว์สดจริงให้ลด `num-server-rounds` ใน `pyproject.toml` กลับลงมา ไม่งั้น 100 รอบใช้เวลานานกว่ามาก

### 2. ทดสอบโมเดลที่ shipped มาแล้ว (`predict.py`)

`predict.py` โหลด `best_fl_model.pt` (โมเดลที่ commit มาพร้อม repo) มาทดสอบกับภาพจาก CIFAR-10 test set แล้วโชว์ตารางทายถูก/ผิด — ไม่ต้องเทรนใหม่ รันได้เลย

```bash
source .venv/bin/activate
cd CS268-Federated-Learning

python predict.py
# → โชว์ตารางทายถูก/ผิด เซฟภาพ prediction_demo.png
```

เรื่องอื่น ๆ ที่ควรรู้:
- ตั้ง `HF_HUB_OFFLINE=1` กับ `HF_DATASETS_OFFLINE=1` ไว้ในสคริปต์แล้ว พอ CIFAR-10 ถูกแคชครั้งแรก รันซ้ำจะไม่แตะเน็ตอีกเลย
- เลือกอุปกรณ์ให้อัตโนมัติ: MPS (ถ้าใช้ Mac) > CUDA > CPU
- ทุกอย่าง seed ไว้หมด รันกี่ครั้งผลก็เหมือนเดิม

### 3. เดโมพยากรณ์แบบเต็ม (`predict_demo.py`)

อันนี้ทำเป็นเมนูให้เลือกเลย ใช้โมเดลตัวเดียวกับ `predict.py` (`best_fl_model.pt`)

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python predict_demo.py          # เปิดเมนู
python predict_demo.py 3        # หรือข้ามเมนู สั่งโหมดที่ต้องการเลย (1=A, 2=B, 3=ทั้งคู่, 4=สุ่มตัวอย่าง)
```

- **Part A** — accuracy จริงบน CIFAR-10 test set เต็มชุด 10,000 ภาพ (ตัวเลข ~91% ที่อยู่ในรายงาน มาจากโมเดลตัวนี้)
- **Part B** — อยากลองทายรูปของตัวเองก็วางไฟล์ `.jpg`/`.png` ลงใน `demo_images/` (โฟลเดอร์ว่างที่เตรียมไว้ให้แล้ว) แล้วรันใหม่ ถ้าโฟลเดอร์ว่างมันจะข้ามให้เองพร้อมบอกวิธีใช้

### สคริปต์อื่น ๆ ที่แถมมาด้วย

| สคริปต์ | ทำอะไร |
|---|---|
| `centralized_train.py` | เบสไลน์ไม่กระจาย เทรนโมเดลเดียวบนข้อมูลเต็มชุด ไว้เทียบกับ FL |
| `simulate_quick.py` | ย่อรอบของ `simulate.py` ไว้เช็คเร็ว ๆ ว่าโค้ดยังรันได้ |

## ผลการทดลอง

`simulate.py` (Flower จริง, 5 SuperNode) ตั้ง config เริ่มต้นไว้ตรงกับที่รายงานระบุสำหรับ FedAvg แล้ว — max 100 รอบ, batch size 128, early stopping patience 7 (`pyproject.toml`)

ตารางด้านล่างเป็นผลจากรันครั้งก่อนหน้าด้วย **config เก่า** (max 20 รอบ, batch 64 — ตอนนั้นย่อไว้ให้จบไวสำหรับโชว์สดในห้อง) ยังไม่ได้รันซ้ำด้วย config ปัจจุบัน เก็บไว้ให้ดูเป็นตัวอย่างว่ากลไก Flower/FedAvg ทำงานได้จริงเท่านั้น ตัวเลขจะไม่ตรงกับ config 100 รอบ/batch 128 ด้านบน — ถ้าต้องการผลที่ตรงกับ config ใหม่ต้องรัน `python simulate.py` ใหม่ (ใช้เวลานานกว่าเดิมมากเพราะรอบเยอะขึ้น):

| รอบ | Accuracy | Loss |
|---|---|---|
| 0 (เริ่มต้น) | 10.14% | 2.430 |
| 1 | 21.43% | 2.234 |
| 2 | 46.74% | — |

**ตัวเลขหลักในรายงาน (91.18% ที่รอบ 57) ไม่ได้มาจาก `simulate.py` ในรีโปนี้** — มันมาจาก FedAvg ที่ผมเขียนเองล้วน ๆ บน Colab แยกต่างหาก (notebook นั้นไม่ได้ `import flwr` เลย ออกแบบตามสถาปัตยกรรม ServerApp/ClientApp/FedAvg ของ Flower แต่ไม่ได้รันผ่านตัว library จริง) รันเต็มสเกล: ข้อมูล CIFAR-10 เต็มชุด, ไคลเอนต์ IID 5 ราย, 2 local epoch, batch size 128, รันได้ถึง 64 รอบแล้วค่อย early stop (patience 7 รอบ) โดยจุดที่ดีที่สุดตกที่รอบ 57 ได้ 91.18% ส่วนเบสไลน์ centralized (ไม่กระจาย, batch size 64) พีคที่ราว 90% ช่วง epoch 41 — แปลว่า FL ที่รันเต็มรอบไล่ทันเบสไลน์แบบรวมศูนย์ได้จริง ไม่ได้ด้อยกว่าเพราะกระจายข้อมูล

ตารางผลเต็มของรัน Colab นั้น (ตรงกับตาราง `tab:fl-results` ใน `main.tex`):

| รอบ | Global Acc (%) | รอบ | Global Acc (%) |
|---|---|---|---|
| 1  | 10.00 | 40 | 89.74 |
| 5  | 57.52 | 50 | 90.13 |
| 10 | 73.33 | **57** | **91.18** |
| 20 | 84.90 | 64 | 91.07 |
| 30 | 87.92 |    |       |

สรุปสั้น ๆ: `simulate.py` ในรีโปนี้เป็น live demo ที่ใช้ Flower framework จริง แต่ให้ผลลัพธ์คนละชุดกับตัวเลขในรายงาน (รอบน้อยกว่า/accuracy ต่ำกว่ามาก) ส่วน 91.18% ที่อวดในรายงานเป็นผลจาก FedAvg เขียนเองบน Colab ที่รันเต็มสเกลแยกต่างหาก

## FedAvg ทำงานยังไง

ในแต่ละรอบ ต่อไคลเอนต์แต่ละราย (สมมติมี `K` ราย):

1. รับน้ำหนักปัจจุบัน `w_t` จากเซิร์ฟเวอร์
2. เทรนบนข้อมูลตัวเอง `E` epoch → ได้ `w_t^k`
3. เซิร์ฟเวอร์เอาน้ำหนักทุกคนมาเฉลี่ยแบบถ่วงน้ำหนัก:

```
w_(t+1) = Σ_k ( n_k / n ) * w_t^k
```

`n_k` คือจำนวนตัวอย่างของไคลเอนต์ `k`, `n` คือผลรวมทั้งหมด — นี่คือสิ่งที่ `strategy.FedAvg` ใน `server_app.py` ทำ (ผ่านค่า `num-examples` ที่แต่ละไคลเอนต์รายงานกลับมา) ไม่มี magic อะไรซ่อนอยู่

## เรื่องที่อยากเตือนไว้ก่อน

- **`flwr run .` ไม่ทำงานบน Python 3.13** ในเครื่องที่ผมใช้ — SuperNode ค้างที่ `pending` ตลอด นี่ไม่ใช่บั๊กของโค้ดในนี้ ผมตั้งใจข้ามไปใช้ `_run_simulation()` แทนใน `simulate.py`
- **อย่าสับสนตัวเลขสองชุด** — `fl_round_results.json` คือผลจากเดโมย่อที่รันสด ๆ ในห้องด้วย `simulate.py` (accuracy ต่ำกว่าเพราะย่อรอบ/สเกลไว้ให้จบไว) ส่วนตัวเลข 91.18% ในรายงานมาจาก FedAvg เขียนเองบน Colab ที่รันเต็มสเกล เป็นคนละการทดลองกัน ไม่ได้มาจาก `simulate.py`
- ดาวน์โหลด CIFAR-10 แค่ครั้งแรกที่รันสคริปต์ หลังจากนั้นมีตัวแปร `HF_*_OFFLINE=1` ทำให้รันออฟไลน์ได้เสมอ
- ไม่มี GPU ก็รันได้ สคริปต์เลือกอุปกรณ์ให้อัตโนมัติ

## เครดิต

ฐานของโปรเจกต์ (`pytorchexample/` และโครงตัวอย่างเดิม) มาจาก `quickstart-pytorch` ของ [`adap/flower`](https://github.com/adap/flower) ภายใต้ Apache-2.0 (ดู `LICENSE`) ส่วน early stopping, การประกอบร่าง `_run_simulation()` ให้รัน in-process, และเครื่องมือพยากรณ์/แสดงผลทั้งหมด ผมเขียนต่อยอดขึ้นมาเองสำหรับงานวิชานี้ ส่วน FedAvg ที่เขียนเองล้วน ๆ (ตัวที่ให้ผล 91.18% ในรายงาน) อยู่ใน Colab notebook แยกต่างหาก ไม่ได้รวมมาในรีโปนี้
