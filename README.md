# AGV World Model 진단 시뮬레이터

KSC2026 발표 논문 「다중 AGV 물류 창고에서 World Model의 상호작용 예측과 정책 평가 신뢰성을 진단하는 시뮬레이터의 설계와 구현」의 시뮬레이터와 실험 코드입니다.

- 작성자: 윤준권
- 지도 교수: 이수안

![시뮬레이터 화면: 왼쪽 실제 창고, 오른쪽 World Model 예측](docs/screenshot.png)

## 용어

**AGV(Automated Guided Vehicle, 무인 운반 로봇)**
물류 창고나 공장에서 사람 없이 짐을 싣고 정해진 경로를 따라 움직이는 로봇입니다. 여러 대가 좁은 통로를 함께 쓰기 때문에 서로 길을 막아 기다리는 정체가 생깁니다.

**World Model**
지금 상태와 행동을 넣으면 다음 상태를 예측하는, 데이터로 학습한 모델입니다. "이렇게 움직이면 세상이 어떻게 바뀔까"를 미리 계산해 볼 수 있어서, 로봇을 실제로 움직이지 않고 그 안에서 정책을 시험하는 데 쓰려는 연구가 늘고 있습니다. 이 프로젝트의 World Model은 AGV들의 다음 위치를 예측하는 작은 신경망(MLP)이고, 정답 규칙 시뮬레이터와 나란히 돌려 어디서 틀리는지 확인합니다.

## 무엇을 하는 프로그램인가

- 12×12 물류 창고에서 AGV 2·4·6대가 움직이는 **규칙 기반 시뮬레이터(정답)**와, 데이터로 학습한 **World Model(예측)**을 나란히 돌립니다.
- World Model이 어디서 틀리는지(대기·비킴 같은 AGV 사이 상호작용)를 step마다 대조해 보여 줍니다.
- 같은 정책을 실제 창고와 World Model 안에서 함께 실행해, World Model로 한 정책 평가가 실제와 같은 결론을 내는지 비교합니다.

창고 규칙: 2×3 선반 블록 6개, 선반 사이 통로는 일방통행. 자기 AGV(ego) 1대만 행동(상·하·좌·우·정지)을 받고, 나머지 AGV는 두 정거장 사이를 최단 경로로 왕복하며 막히면 대기하고 정면으로 마주치면 비킵니다. 정거장 도착 뒤 2 step 적재, 수직으로 꺾을 때 1 step 회전, 짐을 실으면 절반 속도로 움직입니다.

## 바로 실행하기

### 방법 1: 실행 파일(Windows, 설치 불필요)

[Releases](../../releases)에서 `AGV_WorldModel_Simulator.exe`를 내려받아 실행합니다. AGV 2·4·6대 모델이 들어 있습니다.

### 방법 2: Python

```bash
pip install -r requirements.txt
python viewer_warehouse.py
```

`model/agv2·agv4·agv6/`에 학습된 모델(seed 0)이 들어 있어 PyTorch 없이 NumPy만으로 예측합니다. Windows, Python 3.14에서 확인했습니다.

옵션 예: `python viewer_warehouse.py --agvs 6 --policy yield --closed`

### 화면 조작

| 키 | 동작 |
|---|---|
| Space | 자동 재생 / 정지 |
| → | 한 step 진행(ego는 선택한 정책대로) |
| P | ego 정책 바꾸기: 무작위 → 최단 경로 → 양보 → 우회 |
| C | 판단 방식 바꾸기: 같은 행동 재생 ↔ 정책 평가(World Model 쪽 ego가 예측 상태를 보고 스스로 판단) |
| M | 수동 모드(방향키로 ego 이동, S는 정지) |
| 2 / 4 / 6 | AGV 대수 바꾸기 |
| Y | 예측을 실제 상태로 다시 맞춤 |
| R / N | 처음부터 / 새 초기 상태 |
| G | 화면 저장 |
| Esc | 종료 |

화면 읽기: 왼쪽은 실제, 오른쪽은 예측입니다. 노란 테두리는 다른 AGV에 막혀 대기한 AGV, 빨간 테두리는 예측이 틀린 AGV, 오른쪽의 빈 원은 실제 위치입니다. 아래 "성적" 줄은 같은 정책을 실제와 World Model 안에서 실행한 누적 성적입니다.

## 실험 재현

```bash
pip install -r requirements-experiments.txt
# 학습·예측 평가(AGV 4대, seed 0~4). 학습 데이터는 처음 실행할 때 생성해 results/cache/에 저장한다.
python run_warehouse.py --config configs/warehouse_real.json --set env.num_agvs=4 --run-name whr_agv4
# 정책 평가(실제 대 World Model 안)
python run_policy_eval.py --run results/whr_agv4 --split test
# 개입 실험(한쪽 예측만 실제 규칙으로 바꿈)
python run_policy_eval.py --run results/whr_agv4 --split test --models agent agent_true_others agent_true_ego --out results/policy_int_whr_agv4_test
# 단위 시험
python tests/test_warehouse.py
python tests/test_realism.py
python tests/test_policies.py
```

- AGV 단위 모델 학습은 GPU(RTX 4070 SUPER)에서 seed당 약 20분 걸렸습니다. 다단계 학습(`--set train.rollout_k=5`)은 4~7배 더 걸립니다.
- 같은 seed면 데이터와 결과가 같게 나옵니다.

### 들어 있는 결과(`results/`)

실험 결과의 원자료(CSV·JSON)입니다. 용량 때문에 학습 데이터 캐시와 학습 가중치(.pt)는 넣지 않았습니다(위 명령으로 다시 만들 수 있습니다).

| 결과 | 파일 |
|---|---|
| 예측 정확도(1~10 step 전체 일치율, 사건별 정확도, 정체 F1, 첫 오류) | `results/whr_agv{2,4,6}/`, 요약 `results/whr_summary.json` |
| 정책 평가(실제 대 World Model 안 정책 성적·비교 일치율) | `results/policy_whr_agv{2,4,6}_test/`, 요약 `results/policy_whr_summary.json` |
| 개입 실험(ego 또는 다른 AGV 예측만 실제 규칙으로 바꿈) | `results/policy_int_whr_agv{2,4,6}_test/`, 요약 `results/policy_int_whr_summary.json` |
| 다단계(rollout) 학습 비교 | `results/whrms_agv{4,6}_s{0,1,2}/`, `results/multistep_compare*.json` |
| 정책 비교의 불확실성·동률 처리·행동 분포 분석 | `results/feedback_uncertainty_ties.json`(`analysis_feedback.py`), `results/feedback_shift.json`(`analysis_shift.py`) |
| 재학습 재현·데이터 누수 검사 | `results/whr_agv{2,4,6}_repro/`, `results/audit_whr.json`(`audit_warehouse.py`) |
| 설정 결정(검증 집합) | `results/tune_whr_agv4_valid/`, `results/tune_whrms_k{3,5}_agv4_valid/` |

## 파일 구성

| 경로 | 내용 |
|---|---|
| `viewer_warehouse.py` | 시뮬레이터 화면 |
| `wm/warehouse.py` | 창고 환경(정답 규칙) |
| `wm/wh_models.py` | World Model(전체 상태 MLP, AGV 단위 모델) |
| `wm/wh_eval.py` | 규칙 모델, 사건별·정체·첫 오류 평가 |
| `wm/wh_policies.py`, `wm/wh_policy_eval.py` | ego 정책 4개, 정책 평가 |
| `wm/wh_load.py`, `wm/np_model.py` | 모델 읽기, NumPy 예측, 개입 실험 |
| `wm/train.py` | 학습(1-step, 다단계) |
| `run_warehouse.py`, `run_policy_eval.py` | 실험 실행 |
| `analysis_*.py`, `summarize_*.py`, `compare_multistep.py`, `audit_*.py` | 분석·요약·검사 |
| `export_weights.py`, `build_exe.ps1` | 실행 파일용 가중치 변환, 실행 파일 빌드 |
| `configs/warehouse_real.json` | 실험 설정(적재·회전·감속 규칙 포함) |
| `run.py`, `wm/env.py` 등 | 초기 Grid World 실험 코드(설정 함수 등을 다른 스크립트가 가져다 씀) |

## 참고

- 시뮬레이터 개발에 생성형 AI를 사용했습니다.
- 라이선스: MIT(`LICENSE`)
