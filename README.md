<div align="center">

# 손말 (Sonmal)

**실시간 한국어 수어(지문자) 번역 · 따라하기 코치 · 맞춤형 ML 데이터 스튜디오**

[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=white)](./web)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12+-009688?logo=fastapi&logoColor=white)](./server)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-WASM%2FWebGL-0097A7)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![On-Device](https://img.shields.io/badge/Vision-100%25%20On--Device-4CAF50)](#개인정보-보호-및-보안-설계)

[주요 기능](#주요-기능) · [빠른 시작](#빠른-시작-v2) · [v1 → v2 변화](#한눈에-보는-변화-v1--v2) · [기술 상세](#핵심-기술-상세-v2) · [1차 개발 아카이브](#1차-개발-v1-아카이브)

</div>

---

웹캠으로 한국어 수어(지문자)를 실시간 인식하여 **한글 텍스트와 음성(TTS)**으로 변환하고, 5단계 따라하기 코치와 맞춤형 모델 재학습까지 브라우저에서 바로 경험할 수 있는 프로젝트입니다.

- **1차 개발 (v1)**: OpenCV · MediaPipe · KNN 기반 데스크톱 프로토타입 구현 및 한계점 도출
- **2차 개발 (v2)**: 94차원 방향 인지 피처 · 브라우저 1ms MLP 추론 · 두벌식 표준 한글 오토마타 · 웹 데이터 스튜디오로 전면 고도화

---

## 주요 기능

| 기능 | 설명 |
| :--- | :--- |
| **실시간 번역** | 브라우저 내 MediaPipe WASM/WebGL + MLP 추론(1ms)으로 지문자를 실시간 한글 조합 및 한국어 TTS 출력 |
| **따라하기 코치** | 지문자 가이드 카드와 실시간 안정화 피드백을 통한 5단계 학습 및 개인 손 맞춤 보정 |
| **데이터 스튜디오** | 코드 수정 없이 39종 라벨 샘플 수집(3초 카운트다운 자동 녹화) → 원클릭 재학습 & CV 정확도/혼동 쌍 리포트 |
| **문장 자동 교정** | 조합된 한글 문장을 규칙 기반 또는 선택적 Gemini API로 자연스럽게 교정 |
| **온디바이스 프라이버시** | 웹캠 영상은 브라우저 내부에서만 처리되며 외부 서버로 전송·저장되지 않음 |

---

## 빠른 시작 (v2)

> [!TIP]
> 최초 서버 기동 시 기존 `KNN/dataset.csv`를 정제해 **15차원 호환 초기 모델**을 자동 생성하므로, 별도 데이터 수집 없이 설치 직후 바로 테스트할 수 있습니다.

### 1. Backend 서버 실행 (`Python 3.12+`)

```bash
cd server
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 서버 실행 (초기 모델 자동 생성)
uvicorn app.main:app --reload --port 8000
```

> [!NOTE]
> 환경변수 `GEMINI_API_KEY`를 설정하면 LLM 기반 문장 자동 교정이 활성화됩니다. 미설정 시 규칙 기반 교정으로 자동 동작합니다.

### 2. Frontend 개발 서버 실행 (`Node.js 20+`)

```bash
cd web
npm install
npm run dev
```

브라우저에서 `http://localhost:5173` 접속 후 바로 사용해 보세요:
1. **실시간 번역** 탭에서 웹캠을 켜거나 가상 자소 패드로 한글 조합 · TTS · 문장 교정을 테스트합니다.
2. **데이터 스튜디오** 탭에서 원하는 라벨의 94차원 샘플을 수집하고 **자동 최적 학습**을 실행하면 방향 인지 94-dim 모델로 즉시 전환됩니다.

<details>
<summary><b>🧪 자동화 테스트 및 프로덕션 빌드 명령어 보기</b></summary>

<br>

```bash
# Backend ML & API 테스트 (5 tests)
cd server && .venv/bin/pytest -v

# Frontend 한글 오토마타, 피처 추출, 추론기, 코치·안정화 테스트 (16 tests) 및 빌드
cd web && npm test && npm run build
```

</details>

---

## 한눈에 보는 변화 (v1 → v2)

| 항목 | 1차 개발 (v1 — 프로토타입) | 2차 개발 (v2 — 서비스 고도화) |
| :--- | :--- | :--- |
| **실행 환경** | 로컬 Python 데스크톱 (OpenCV 창) | **웹 애플리케이션** (React + TypeScript + MediaPipe WASM/WebGL) |
| **피처 표현** | 15차원 관절 각도 (회전 불변 → `ㅏ/ㅗ` 구분 불가) | **94차원 방향·회전 인지 피처** + 기존 15차원 호환 모드 |
| **분류 모델** | 단순 KNN (`k=3`), 전환 동작·신뢰도 필터 없음 | **MLP 신경망 (`StandardScaler + MLP`)**, 브라우저 1ms 추론 + 안정화 게이트 |
| **한글 조합** | 고정 3단계(`초→중→종`) 상태 머신 | **두벌식 표준 한글 오토마타** (받침 없는 글자, 도깨비불, 겹받침 11종, 복합 모음 7종) |
| **데이터 수집** | 코드 내 라벨 번호 하드코딩 (`KNN/signStudy.py`) | **웹 데이터 스튜디오** (39종 라벨 보드, 3초 자동 수집, 원클릭 재학습 리포트) |
| **출력 및 확장** | OpenCV 화면 텍스트 출력 | **Web Speech API 한국어 TTS** + **문장 자동 교정** (규칙 기반 / Gemini API) |

---

## 핵심 기술 상세 (v2)

> 관련 코드: [`web/`](./web) (Frontend) · [`server/`](./server) (Backend & ML Pipeline)

1차 개발의 한계를 근본적으로 해결하기 위해 **브라우저 내 실시간 추론(Zero-Latency) + FastAPI ML 학습/교정 서버** 구조로 전면 재설계했습니다. 각 항목을 펼쳐 상세 설계를 확인할 수 있습니다.

<details>
<summary><b>1. 94차원 방향·회전 인지 피처 엔지니어링</b> — <code>features.py</code> / <code>features.ts</code></summary>

<br>

- **피처 구성 (총 94차원)**: 관절 각도(15) + **손바닥 법선 벡터(3)** + **손 방향 기저 벡터(6)** + **정규화 3D 상대좌표(60)** + **손가락 끝 간 거리(10)**
- 기존 15차원 회전 불변 각도로는 구분할 수 없었던 손의 앞/뒷면과 방향 차이(`ㅏ` vs `ㅗ`, `ㅠ` vs `ㅅ`, `ㄱ` vs `ㄴ`)를 명확히 분리합니다.
- 설치 직후 즉시 테스트할 수 있도록 기존 `KNN/dataset.csv`(빈 줄 정제 후 659샘플, 33클래스) 기반 **15차원 호환 모드(CV 94.7%)**도 함께 지원합니다.

</details>

<details>
<summary><b>2. 브라우저 1ms MLP 추론 + 안정화 게이트</b> — <code>classifier.ts</code></summary>

<br>

- 서버에서 학습한 `StandardScaler + MLPClassifier` 가중치(`model_weights.json`)를 브라우저로 내려받아 WebGL/WASM MediaPipe와 함께 **30~60 FPS**로 로컬 추론합니다.
- 3단계 안정화 파이프라인으로 의도치 않은 전환 동작·중복 입력을 차단합니다:
  - **Velocity Gate**: 손이 빠르게 이동 중인 전환 동작 무시
  - **Confidence Threshold**: 신뢰도 기준 미달 프레임 필터링
  - **Hold-to-Commit**: 일정 시간 유지 프로그레스 바 + 입력 후 쿨다운 적용

</details>

<details>
<summary><b>3. 두벌식 표준 한글 조합 오토마타</b> — <code>hangulAutomata.ts</code></summary>

<br>

- 받침 없는 글자(`가나다`) 및 도깨비불 현상(`한글`, `안자`) 완벽 지원
- **11종 겹받침** (`ㄳ, ㄵ, ㄶ, ㄺ, ㄻ, ㄼ, ㄽ, ㄾ, ㄿ, ㅀ, ㅄ`)
- **7종 복합 모음** (`ㅘ, ㅙ, ㅚ, ㅝ, ㅞ, ㅟ, ㅢ`)
- **쌍자음** (전용 라벨 입력 + 2연속 입력 토글 지원) 및 **자소 단위 Backspace**

</details>

<details>
<summary><b>4. 맞춤형 데이터 스튜디오 & 원클릭 재학습</b> — <code>DataStudioView.tsx</code></summary>

<br>

- 코드 수정 없이 웹 UI에서 **39개 라벨**(자음 19, 모음 17, 제어 3)의 샘플 수집 현황을 한눈에 확인합니다.
- `3초 카운트다운 자동 녹화` → `원클릭 재학습` → `교차검증(CV) 정확도 및 주요 혼동 쌍(Top Confusions) 리포트`까지 브라우저에서 완결됩니다.

</details>

<details>
<summary><b>5. 한국어 TTS 음성 출력 & 문장 자동 교정</b> — <code>tts.ts</code> / <code>corrector.py</code></summary>

<br>

- **Web Speech API (`ko-KR`)** 기반 실시간 한국어 음성 출력
- **규칙 기반 교정**을 기본으로 제공하며, `GEMINI_API_KEY` 설정 시 **Gemini API 기반 자연어 문장 교정**으로 자동 확장됩니다.

</details>

---

## 프로젝트 구조

<details>
<summary><b>📁 디렉터리 구조 펼치기 (<code>signLang/</code>)</b></summary>

<br>

```text
signLang/
├── KNN/                          # [1차 개발] 한국어 지문자 KNN 프로토타입 및 dataset.csv
├── EnglishSign/                  # [1차 개발] 영어 지문자 KNN 프로토타입
├── sign_language_data/           # 수어 가이드 이미지
├── server/                       # [2차 개발] FastAPI + scikit-learn ML 학습/교정 서버
│   ├── app/
│   │   ├── core/labels.py        # 39종 표준 라벨 정의
│   │   ├── ml/features.py        # 94차원 / 15차원 피처 추출기
│   │   ├── ml/dataset.py         # 레거시 CSV 정제 및 v2 JSONL 데이터셋 관리
│   │   ├── ml/trainer.py         # MLP 학습, 교차검증, model_weights.json Export
│   │   ├── services/corrector.py # 규칙 기반 + 선택적 Gemini API 문장 교정
│   │   └── main.py               # FastAPI 엔드포인트 및 CORS 설정
│   └── tests/test_ml_pipeline.py # Backend ML & API 자동화 테스트
└── web/                          # [2차 개발] React + TypeScript + Vite + MediaPipe 웹 앱
    └── src/
        ├── core/                 # HangulAutomata, features, BrowserMLPClassifier, coach, calibration, TTS, API
        ├── hooks/                # useHandTracker (MediaPipe HandLandmarker)
        └── components/           # TranslatorView, CoachView, DataStudioView, SignGuideCard, BrandLogo
```

</details>

---

## 개인정보 보호 및 보안 설계

- **웹캠 영상 외부 비전송 (On-Device Vision)**: `@mediapipe/tasks-vision`이 브라우저 내부(WebAssembly/WebGL)에서 실행되어 웹캠 영상·얼굴·배경은 서버나 외부로 전송·저장되지 않습니다.
- **로컬 저장 및 원클릭 삭제**: 개인 손 맞춤 보정(`IndexedDB`)과 5단계 학습 진도(`localStorage`)는 사용자 브라우저에만 저장되며, 앱 하단 **개인정보 및 보안 안내**에서 즉시 전체 삭제할 수 있습니다.

<details>
<summary><b>🔒 API 보호 정책 및 HTTP 보안 헤더 상세</b></summary>

<br>

- **문장 교정 API 보호 (`/api/correct`)**: 최대 1,000자 입력 제한, 8초 타임아웃, `Cache-Control: no-store` 및 사용자 문장 미로깅 정책을 적용하며 UI에서 외부 전송 가능성을 사전 고지합니다.
- **HTTP 보안 헤더 (`web/vercel.json`)**:
  - `Permissions-Policy: camera=(self), microphone=(), geolocation=()`
  - `X-Frame-Options: DENY`
  - `X-Content-Type-Options: nosniff`
  - `Referrer-Policy: strict-origin-when-cross-origin`
- **CORS 제한 (`server/app/main.py`)**: FastAPI CORS를 화이트리스트(`ALLOWED_ORIGINS`)로 제한합니다.

</details>

---

## 1차 개발 (v1) 아카이브

> OpenCV + MediaPipe + KNN 데스크톱 프로토타입 (`KNN/DetectKNN.py`, `KNN/signStudy.py`, `KNN/dataset.csv`, `EnglishSign/signDetect.py`, `sign_language_data/`)

<details>
<summary><b>🎥 v1 시연 영상(GIF) 보기</b> — 훈련 / 인식 출력 / 초성+중성 조합</summary>

<br>

웹캠에서 MediaPipe Hands로 손 랜드마크를 검출하고, 관절 간 각도를 추출해 KNN 알고리즘으로 한국어 지문자를 분류·출력하는 데스크톱 프로그램입니다.

| 수어 인식 훈련 (`signStudy.py`) | 수어 인식 후 텍스트 출력 (`DetectKNN.py`) | 초성 + 중성 조합 출력 |
| :---: | :---: | :---: |
| ![signStudy](https://github.com/sehwan12/signLang/assets/58384653/f6241e2c-486f-4be1-babc-ec61cd0e9f36) | ![signDetect](https://github.com/sehwan12/signLang/assets/58384653/73468da7-a555-4f43-81f9-dfe8e2f05857) | ![signDetect2](https://github.com/sehwan12/signLang/assets/58384653/a86d1a69-a3ad-47d7-bede-5e8597e4d958) |

</details>

<details>
<summary><b>⚙️ v1 배경지식 및 동작 과정</b></summary>

<br>

![mediapipe_hand](https://github.com/sehwan12/signLang/assets/58384653/56cc5552-a3cb-4d1c-b953-499230fd57aa)

- **MediaPipe Hands**: 손의 21개 관절 랜드마크를 3차원 좌표로 추출하고, 인접 관절 간 벡터를 구성합니다.
- **KNN (K-Nearest Neighbors)**: 유클리디안 거리 기반으로 가장 가까운 `k=3`개 학습 샘플의 라벨을 참조해 현재 손동작을 분류합니다.
- **처리 과정**:
  1. 21개 랜드마크의 뺄셈 연산으로 20개 본(bone) 벡터를 생성하고, 인접 벡터 간 사잇각 15개를 계산합니다.
  2. `KNN/signStudy.py`에서 `a` 키를 눌러 손동작 각도 데이터를 `test.txt`에 수집한 뒤, 무작위 20개 샘플을 `KNN/dataset.csv`에 추가합니다.
  3. `KNN/DetectKNN.py`에서 `dataset.csv`로 KNN 모델을 학습하고, 실시간 웹캠 입력을 분류해 한글로 조합·출력합니다.
  4. 한글/영어 수어 참고 이미지는 `sign_language_data/`에서 확인할 수 있습니다.

</details>

<details>
<summary><b>⚠️ v1에서 확인된 한계점 (v2 고도화 배경)</b></summary>

<br>

1. **클래스 증가에 따른 인식률 저하**: 영어 지문자 대비 한국어 자음·모음 동작 수가 많아지면서 단순 KNN + 라벨당 20개 샘플로는 분류 경계가 불안정해짐 (쌍자음 4종 데이터 누락).
2. **손 방향·앞뒷면 구분 불가**: 15개 관절 각도는 회전 불변(Rotation-Invariant) 특성이라, 손가락 모양은 같고 앞/뒷면이나 방향만 다른 글자(`ㅏ` vs `ㅗ`, `ㅠ` vs `ㅅ`, `ㄱ` vs `ㄴ`)를 구분하지 못함.
3. **한글 조합 엔진 제약**: `초성 → 중성 → 종성` 고정 3단계 구조로 인해 받침 없는 글자(`가나다`)나 겹받침(`ㄵ`, `ㄺ`, `ㅄ` 등)을 정상 조합하지 못함.
4. **전환 동작 오인식 및 수집 UX 불편**: 동작 전환 중에도 매 프레임 즉시 입력되며, 새 데이터를 수집하려면 코드의 라벨 번호를 직접 수정해야 함.

</details>

---

## 참조 (References)

- https://developeralice.tistory.com/12
- https://hangeul.naver.com/font (나눔글꼴)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
