<div align="center">

# 손말 (Sonmal)

**브라우저 온디바이스 실시간 한국어 지문자(수어) 번역 · 따라하기 코치 · 맞춤형 ML 데이터 스튜디오**

[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=white)](./web)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12+-009688?logo=fastapi&logoColor=white)](./server)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-WASM%2FWebGL-0097A7)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![Privacy](https://img.shields.io/badge/Vision-On--Device%20(No%20Video%20Upload)-4CAF50)](#개인정보-보호-및-보안-설계)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)

[아키텍처](#시스템-아키텍처-및-기술-의사결정) · [v1 → v2 고도화](#v1--v2-고도화-요약) · [성능 및 한계](#모델-평가-지표-및-범위-한계) · [빠른 시작](#빠른-시작-v2) · [보안 설계](#개인정보-보호-및-보안-설계)

</div>

---

## 화면 미리보기 (v2)

| 실시간 수어 번역 (`?tab=translate`) | 5단계 따라하기 코치 (`?tab=coach`) | 맞춤형 ML 데이터 스튜디오 (`?tab=studio`) |
| :---: | :---: | :---: |
| ![v2 실시간 수어 번역](./docs/assets/v2-translator.png) | ![v2 5단계 따라하기 코치](./docs/assets/v2-coach.png) | ![v2 맞춤형 ML 데이터 스튜디오](./docs/assets/v2-studio.png) |

웹캠으로 **한국어 정적 지문자**를 실시간 인식해 한글 텍스트와 음성(TTS)으로 출력하고, 5단계 따라하기 코치와 맞춤형 94차원 모델 재학습까지 브라우저에서 바로 수행하는 프로젝트입니다.  
**1차 개발(v1)**에서 OpenCV·MediaPipe·KNN 데스크톱 프로토타입의 한계를 검증한 뒤, **2차 개발(v2)**에서 방향 인지 피처·경량 브라우저 MLP·두벌식 한글 오토마타·웹 데이터 스튜디오로 전면 재설계했습니다.

| 항목 | 내용 |
| :--- | :--- |
| **개발 형태 / 역할** | 개인 프로젝트 — 기획 · ML 파이프라인 · FastAPI 백엔드 · React/TypeScript 프론트엔드 단독 설계 및 구현 |
| **개발 기간** | v1 프로토타입 (`2024.05`) → v2 웹 서비스·ML 파이프라인 고도화 (`2026.12`) |
| **핵심 가치** | 웹캠 영상 외부 비전송(온디바이스 추론), 코드 수정 없는 39종 지문자 수집·재학습, 표준 한글 조합·TTS |

---

## 시스템 아키텍처 및 기술 의사결정

```mermaid
flowchart LR
    subgraph Browser["Browser (On-Device / Low-Latency)"]
        Cam["Webcam Stream"] --> MP["MediaPipe HandLandmarker\n(WASM / WebGL)"]
        MP --> Feat["Feature Extractor\n(94-dim / 15-dim)"]
        Feat --> MLP["BrowserMLPClassifier\n(JSON Weights Forward Pass)"]
        MLP --> Gate["Stability Gate\n(Velocity + Confidence + Hold)"]
        Gate --> Auto["두벌식 HangulAutomata"]
        Gate --> Coach["5단계 따라하기 코치\n+ IndexedDB 개인 보정"]
        Auto --> TTS["Web Speech API (ko-KR)"]
    end

    subgraph Server["FastAPI Server (Optional / Full-Stack)"]
        Studio["/api/samples\nJSONL 데이터셋 저장"] --> Train["/api/model/train\nStandardScaler + MLP + 5-Fold CV"]
        Train --> Weights["/api/model/weights\nmodel_weights.json"]
        Correct["/api/correct\n규칙 기반 / 선택적 Gemini API"]
    end

    Weights -. "가중치 로드 (미연결 시 정적 파일 폴백)" .-> MLP
    Browser -- "랜드마크 좌표만 전송 (영상 비전송)" --> Studio
    Auto -. "선택적 문장 교정 요청 (텍스트만 전송)" .-> Correct
```

<details>
<summary><b>💡 주요 기술 의사결정 (왜 CNN이 아니라 MLP인가? / 왜 학습만 서버로 분리했는가?)</b></summary>

<br>

- **이미지 CNN 대신 랜드마크 기반 MLP를 선택한 이유**: 원본 프레임에 CNN을 적용하면 배경·조명·피부색 변화에 취약하고 수천 장 이상의 데이터가 필요합니다. MediaPipe `HandLandmarker`가 추출한 21개 3D 관절 좌표에서 기하 피처(94차원)를 구성하면 소량 샘플(클래스당 수십 개)로도 빠르게 수렴하며, 내보낸 가중치 파일(`model_weights.json`)이 약 57KB 수준으로 가벼워 브라우저에서 즉시 로드·추론할 수 있습니다.
- **추론은 브라우저, 학습만 서버로 분리한 이유**: 실시간 웹캠 프레임을 서버로 스트리밍하면 네트워크 지연과 개인정보 침해 우려가 발생합니다. 따라서 **추론은 100% 브라우저 온디바이스**로 처리해 저지연과 프라이버시를 확보하고, `scikit-learn` 기반 교차검증(Stratified K-Fold)과 데이터셋 영속화가 필요한 **학습·교정만 FastAPI 서버**가 담당하도록 역할을 분리했습니다.

</details>

---

## v1 → v2 고도화 요약

| 영역 | 1차 개발 (v1 — 프로토타입) | 2차 개발 (v2 — 서비스 고도화) |
| :--- | :--- | :--- |
| **실행 환경** | 로컬 Python 데스크톱 (OpenCV 창) | **웹 앱** (React + TypeScript + MediaPipe WASM/WebGL) |
| **피처 표현** | 15차원 관절 각도 (회전 불변 → `ㅏ/ㅗ`, `ㅠ/ㅅ` 혼동) | **94차원 방향·회전 인지 피처** + 초기 테스트용 15차원 호환 모드 |
| **분류 · 안정화** | 단순 KNN (`k=3`), 전환 동작 필터 없음 | **StandardScaler + MLP** 브라우저 추론 + Velocity/Confidence/Hold 게이트 |
| **한글 조합** | 고정 3단계(`초→중→종`) 상태 머신 | **두벌식 표준 한글 오토마타** (받침 없는 글자, 도깨비불, 겹받침 11종, 복합 모음 7종) |
| **학습 · 코칭** | 코드 내 라벨 번호 하드코딩 (`KNN/signStudy.py`) | **따라하기 코치(5단계 · 개인 보정)** + **데이터 스튜디오**(39종 수집 · 원클릭 재학습) |
| **출력 · 확장** | OpenCV 화면 텍스트 출력 | **Web Speech API 한국어 TTS** + **문장 교정** (규칙 기반 / 선택적 Gemini API) |

<details>
<summary><b>🔎 v2 핵심 모듈 상세 보기 (94차원 피처 · 안정화 게이트 · 한글 오토마타 · 코치 & 스튜디오)</b></summary>

<br>

1. **94차원 방향·회전 인지 피처** ([`features.py`](./server/app/ml/features.py), [`features.ts`](./web/src/core/features.ts))
   - 관절 각도(15) + **손바닥 법선 벡터(3)** + **손 방향 기저 벡터(6)** + **정규화 3D 상대좌표(60)** + **손가락 끝 간 거리(10)** = 총 **94차원**으로 확장해 손의 앞·뒷면과 회전 방향(`ㅏ` vs `ㅗ`, `ㅠ` vs `ㅅ`, `ㄱ` vs `ㄴ`)을 구분합니다.
2. **브라우저 MLP 추론 + 3단계 안정화 게이트 + 지연 분해 HUD** ([`classifier.ts`](./web/src/core/classifier.ts), [`TranslatorView.tsx`](./web/src/components/TranslatorView.tsx))
   - 서버에서 Export한 `StandardScaler + MLPClassifier` 가중치(`model_weights.json`)를 브라우저에서 직접 순전파(Forward Pass)하며, 카메라 상단 HUD에서 **MediaPipe 검출 시간(`MP ms`) · MLP 추론 시간(`MLP ms`) · FPS**를 실시간으로 분리해 표시합니다.
   - **Velocity Gate**(손 이동 중 전환 동작 무시) → **Confidence Threshold**(저신뢰 프레임 필터링) → **Hold-to-Commit**(유지 프로그레스 바 + 쿨다운)으로 중복·오입력을 억제합니다.
   - **왼손 모드(X좌표 좌우 반전 정규화)**와 **카메라 거울 모드** 토글을 지원해 왼손 사용자도 오른손 기준 모델로 바로 인식할 수 있습니다.
3. **두벌식 표준 한글 오토마타** ([`hangulAutomata.ts`](./web/src/core/hangulAutomata.ts))
   - 받침 없는 글자(`가나다`), 도깨비불 현상(`한글`, `안자`), **11종 겹받침**(`ㄳ, ㄵ, ㄶ, ㄺ, ㄻ, ㄼ, ㄽ, ㄾ, ㄿ, ㅀ, ㅄ`), **7종 복합 모음**(`ㅘ, ㅙ, ㅚ, ㅝ, ㅞ, ㅟ, ㅢ`), 쌍자음(전용 라벨 + 2연속 입력 토글), 자소 단위 `Backspace`를 지원합니다.
4. **따라하기 코치 & 데이터 스튜디오** ([`CoachView.tsx`](./web/src/components/CoachView.tsx), [`DataStudioView.tsx`](./web/src/components/DataStudioView.tsx))
   - **따라하기 코치**: 클래스별 평균·표준편차(`class_stats`)를 활용해 틀어진 관절을 시각화하고, 개인 손 맞춤 보정(`IndexedDB`) 및 5단계 진도(`localStorage`)를 제공합니다.
   - **데이터 스튜디오**: 39개 라벨(자음 19 · 모음 17 · 제어 3)의 샘플 현황을 확인하고, 3초 카운트다운 자동 녹화 → 원클릭 재학습 → 5-Fold CV 정확도 및 혼동 쌍(Top Confusions) 리포트를 즉시 확인합니다.
5. **한국어 TTS & 문장 교정** ([`tts.ts`](./web/src/core/tts.ts), [`corrector.py`](./server/app/services/corrector.py))
   - Web Speech API(`ko-KR`)로 조합된 문장을 음성 출력하며, 규칙 기반 공백/문장부호 정리 또는 선택적 Gemini API(`gemini-2.0-flash` 기본) 문장 교정을 제공합니다.

</details>

---

## 모델 평가 지표 및 범위 한계

### 1. 평가 지표와 측정 조건

| 모델 모드 | 입력 차원 / 구조 | 데이터셋 및 클래스 | 검증 지표 (조건) | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| **`legacy15` (초기 호환 모델)** | 15차원 → MLP `(64, 32)` | `KNN/dataset.csv` 정제본 **659샘플, 33클래스** (1인 수집, 클래스당 ~20샘플) | 5-Fold Stratified CV **94.69%** (Train 99.85%) | **주요 혼동 쌍**: `ㅠ ↔ ㅅ` (각 4건), `ㅕ ↔ ㅖ` (4건/2건) — 회전 불변 피처의 한계를 실증 |
| **`enhanced94` (맞춤형 모델)** | 94차원 → MLP `(128, 64)` | 데이터 스튜디오에서 사용자 직접 수집 (최대 **39종 라벨**) | 재학습 시 실시간 **5-Fold CV 정확도 + Top Confusions** 산출 | 사전 번들 공용 데이터셋 없음 (개인 환경·손 모양에 맞춰 재학습하는 구조) |

- **39종 라벨 vs 33클래스 차이**: v2 표준 스키마([`labels.py`](./server/app/core/labels.py))는 자음 19(쌍자음 5종 포함)·모음 17·제어 3(`clear`, `space`, `backspace`)으로 총 **39종**입니다. 초기 `legacy15` 모델은 기존 v1 데이터셋에 **쌍자음 5종(`ㄲ, ㄸ, ㅃ, ㅆ, ㅉ`)과 `backspace` 1종이 누락**되어 **33클래스**로 구성됩니다.
- **CV 수치 해석 시 주의 (한계)**: `legacy15`의 94.69%는 1인이 연속 웹캠 프레임에서 수집한 샘플을 `StratifiedKFold(n_splits=5, shuffle=True)`로 무작위 분할해 측정한 값입니다. 피험자/세션 단위 분할이 아니므로 **미지 사용자나 다른 조명 환경에서의 일반화 정확도보다 과대평가**될 수 있습니다.
- **추론 지연 구조**: 브라우저 전체 파이프라인의 주요 병목은 **MediaPipe `HandLandmarker` WebGL/WASM 추론**(`detectForVideo`, 기기 GPU 기준 30~60 FPS 동작)이며, 그 뒤를 잇는 **JS MLP 순전파**(`BrowserMLPClassifier`)는 소규모 행렬 연산이라 프레임당 1ms 내외의 미미한 오버헤드만 추가합니다. 카메라 활성화 시 상단 HUD에서 `MP ms · MLP ms · FPS`를 실시간으로 직접 확인할 수 있습니다.

### 2. 지원 범위 및 현재 한계

- **단손 정적 지문자 전용**: MediaPipe `numHands: 1` 설정의 한 손 정적 지문자만 인식합니다. **양손 수어, 동적 궤적 수어, 표정(비수지 신호), 한국 수어(KSL) 문법**은 지원하지 않습니다.
- **왼손잡이 / 거울 모드**: 기본 데이터셋은 오른손 기준으로 수집되었으며, 실시간 번역 설정의 **왼손 모드**(`mirrorLandmarksX`)를 켜면 랜드마크 X좌표를 좌우 반전 정규화해 오른손 모델과 동일한 기하 좌표계로 추론합니다. (카메라 화면 좌우 반전 거울 모드도 별도 토글 지원)

---

## 빠른 시작 (v2)

### 실행 모드별 지원 기능

| 실행 모드 | 지원 기능 | 미지원 기능 |
| :--- | :--- | :--- |
| **Frontend 단독 (정적 모드)** | 실시간 번역(초기 `legacy15` 모델), 따라하기 코치, 개인 보정(`IndexedDB`), 가상 자소 패드, 한국어 TTS | 데이터 스튜디오 샘플 업로드/삭제, 94차원 재학습, `/api/correct` 문장 교정 |
| **Frontend + Backend (풀스택)** | 위 전체 기능 + **94차원 샘플 수집 · 원클릭 재학습 · CV 리포트 · 문장 자동 교정** | — |

### 1. 저장소 클론

```bash
git clone https://github.com/sehwan12/signLang.git
cd signLang
```

### 2. Backend 서버 실행 (`Python 3.12+`)

```bash
cd server
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (선택) Gemini 기반 문장 교정 활성화 — 미설정 시 규칙 기반 교정으로 자동 동작
export GEMINI_API_KEY="your-api-key"

# 최초 기동 시 KNN/dataset.csv 기반으로 초기 모델 자동 생성
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend 개발 서버 실행 (`Node.js 20+`)

```bash
cd web
npm install
npm run dev
```

브라우저에서 `http://localhost:5173` 접속 후 **실시간 번역**·**따라하기 코치**·**데이터 스튜디오** 탭을 바로 이용할 수 있습니다.

<details>
<summary><b>🛠️ 트러블슈팅 & 자동화 테스트 명령어</b></summary>

<br>

- **카메라 권한 오류**: 브라우저는 `http://localhost` 또는 `https://` 환경에서만 웹캠(`getUserMedia`)을 허용합니다. 권한을 거부했다면 주소창 좌측 사이트 설정에서 카메라를 허용해 주세요.
- **최초 카메라 시작 지연 / 오프라인 환경**: 첫 실행 시 MediaPipe WASM(`cdn.jsdelivr.net`)과 `hand_landmarker.task`(`storage.googleapis.com`)를 다운로드하므로 인터넷 연결이 필요합니다.
- **포트 충돌 (`8000` / `5173`)**: Backend 포트를 변경할 경우 `web`에서 `VITE_API_URL=http://localhost:<port>` 환경변수를 함께 지정해 주세요.

```bash
# Backend ML & API 테스트
cd server && .venv/bin/pytest -v

# Frontend 오토마타 · 피처 · 추론기 · 코치 테스트 및 프로덕션 빌드
cd web && npm test && npm run build
```

</details>

---

## 개인정보 보호 및 보안 설계

> 웹캠 **영상은 100% 브라우저 온디바이스**로 처리되며 외부로 전송되지 않습니다. 단, **문장 자동 교정(`/api/correct`)**을 사용할 경우 조합된 텍스트만 백엔드(및 `GEMINI_API_KEY` 설정 시 Gemini API)로 전송됩니다.

- **영상 외부 비전송**: `@mediapipe/tasks-vision`이 브라우저 내부(WASM/WebGL)에서 실행되어 웹캠 영상·얼굴·배경은 서버로 전송·저장되지 않습니다.
- **로컬 저장 및 원클릭 삭제**: 개인 손 맞춤 보정(`IndexedDB`)과 5단계 학습 진도(`localStorage`)는 사용자 브라우저에만 저장되며, 앱 하단 **개인정보 및 보안 안내**에서 즉시 전체 삭제할 수 있습니다.

<details>
<summary><b>🔒 API 보호 정책 및 HTTP 보안 헤더 상세</b></summary>

<br>

- **문장 교정 API 보호 (`/api/correct`)**: 최대 1,000자 입력 제한(`pydantic` 검증), 외부 API 호출 타임아웃, 사용자 문장 미로깅 정책을 적용하며 UI에서 외부 전송 가능성을 사전 고지합니다.
- **HTTP 보안 헤더 ([`web/vercel.json`](./web/vercel.json))**:
  - `Permissions-Policy: camera=(self), microphone=(), geolocation=()`
  - `X-Frame-Options: DENY` / `X-Content-Type-Options: nosniff` / `Referrer-Policy: strict-origin-when-cross-origin`
- **CORS 제한 ([`server/app/main.py`](./server/app/main.py))**: FastAPI CORS를 화이트리스트(`ALLOWED_ORIGINS`)로 제한합니다.

</details>

---

## 프로젝트 구조 및 v1 아카이브

<details>
<summary><b>📁 디렉터리 구조 펼치기 (<code>signLang/</code>)</b></summary>

<br>

```text
signLang/
├── docs/
│   ├── assets/                   # v2 3개 탭 UI 스크린샷
│   └── v1-archive.md             # [1차 개발] OpenCV + MediaPipe + KNN 상세 기록 및 시연 GIF
├── LICENSE                       # GNU GPL v3.0 License
├── KNN/                          # [1차 개발] 한국어 지문자 KNN 프로토타입 및 dataset.csv
├── EnglishSign/                  # [1차 개발] 영어 지문자 KNN 프로토타입
├── sign_language_data/           # 수어 가이드 이미지
├── server/                       # [2차 개발] FastAPI + scikit-learn ML 학습/교정 서버
│   ├── app/
│   │   ├── core/labels.py        # 39종 표준 라벨 정의
│   │   ├── ml/features.py        # 94차원 / 15차원 피처 추출기
│   │   ├── ml/dataset.py         # 레거시 CSV 정제 및 v2 JSONL 데이터셋 관리
│   │   ├── ml/trainer.py         # MLP 학습, 5-Fold CV, model_weights.json Export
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

- **1차 개발 (v1) 아카이브**: OpenCV + MediaPipe + KNN 프로토타입의 시연 GIF, 동작 원리, 한계점 분석은 [docs/v1-archive.md](./docs/v1-archive.md)로 분리해 보관하고 있습니다.

---

## 참조 (References)

- [MediaPipe Hand Landmarker 공식 문서](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [scikit-learn `MLPClassifier` 문서](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [MDN Web Speech API](https://developer.mozilla.org/en-US/docs/Web/API/Web_Speech_API)
- [한국어 수어 인식 참고 블로그](https://developeralice.tistory.com/12)
- [네이버 나눔글꼴](https://hangeul.naver.com/font)

## 라이선스

이 프로젝트는 [GNU General Public License v3.0 (GPL-3.0)](./LICENSE)을 따릅니다.
