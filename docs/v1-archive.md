# 1차 개발 (v1) 아카이브 — OpenCV + MediaPipe + KNN 프로토타입

> 관련 코드: [`KNN/DetectKNN.py`](../KNN/DetectKNN.py), [`KNN/signStudy.py`](../KNN/signStudy.py), [`KNN/dataset.csv`](../KNN/dataset.csv), [`EnglishSign/signDetect.py`](../EnglishSign/signDetect.py), [`sign_language_data/`](../sign_language_data)

## 개요 및 시연

웹캠에서 MediaPipe Hands로 손 랜드마크를 검출하고, 관절 간 각도를 추출해 KNN 알고리즘으로 한국어 지문자를 분류·출력하는 데스크톱 프로그램입니다.

| 수어 인식 훈련 (`signStudy.py`) | 수어 인식 후 텍스트 출력 (`DetectKNN.py`) | 초성 + 중성 조합 출력 |
| :---: | :---: | :---: |
| ![signStudy](https://github.com/sehwan12/signLang/assets/58384653/f6241e2c-486f-4be1-babc-ec61cd0e9f36) | ![signDetect](https://github.com/sehwan12/signLang/assets/58384653/73468da7-a555-4f43-81f9-dfe8e2f05857) | ![signDetect2](https://github.com/sehwan12/signLang/assets/58384653/a86d1a69-a3ad-47d7-bede-5e8597e4d958) |

---

## 배경지식 및 동작 과정

![mediapipe_hand](https://github.com/sehwan12/signLang/assets/58384653/56cc5552-a3cb-4d1c-b953-499230fd57aa)

- **MediaPipe Hands**: 손의 21개 관절 랜드마크를 3차원 좌표로 추출하고, 인접 관절 간 벡터를 구성합니다.
- **KNN (K-Nearest Neighbors)**: 유클리디안 거리 기반으로 가장 가까운 `k=3`개 학습 샘플의 라벨을 참조해 현재 손동작을 분류합니다.
- **처리 과정**:
  1. 21개 랜드마크의 뺄셈 연산으로 20개 본(bone) 벡터를 생성하고, 인접 벡터 간 사잇각 15개를 계산합니다.
  2. `KNN/signStudy.py`에서 `a` 키를 눌러 손동작 각도 데이터를 `test.txt`에 수집한 뒤, 무작위 20개 샘플을 `KNN/dataset.csv`에 추가합니다.
  3. `KNN/DetectKNN.py`에서 `dataset.csv`로 KNN 모델을 학습하고, 실시간 웹캠 입력을 분류해 한글로 조합·출력합니다.
  4. 한글/영어 수어 참고 이미지는 [`sign_language_data/`](../sign_language_data)에서 확인할 수 있습니다.

---

## 1차 개발에서 확인된 한계점 (v2 고도화 배경)

1. **클래스 증가에 따른 인식률 저하**: 영어 지문자 대비 한국어 자음·모음 동작 수가 많아지면서 단순 KNN + 라벨당 20개 샘플로는 분류 경계가 불안정해졌습니다(쌍자음 5종 및 `backspace` 데이터 누락 → 33클래스).
2. **손 방향·앞뒷면 구분 불가**: 15개 관절 각도는 회전 불변(Rotation-Invariant) 특성이라, 손가락 모양은 같고 앞/뒷면이나 방향만 다른 글자(`ㅏ` vs `ㅗ`, `ㅠ` vs `ㅅ`, `ㄱ` vs `ㄴ`)를 구분하지 못했습니다.
3. **한글 조합 엔진 제약**: `초성 → 중성 → 종성` 고정 3단계 구조로 인해 받침 없는 글자(`가나다`)나 겹받침(`ㄵ`, `ㄺ`, `ㅄ` 등)을 정상 조합하지 못했습니다.
4. **전환 동작 오인식 및 수집 UX 불편**: 동작 전환 중에도 매 프레임 즉시 입력되며, 새 데이터를 수집하려면 코드의 라벨 번호를 직접 수정해야 했습니다.
