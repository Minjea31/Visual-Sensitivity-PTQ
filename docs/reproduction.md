# 재현 방법

## 1. 공개 점수만으로 검산

Python 3.10 또는 3.11과 NumPy만 있으면 된다. 저장소 최상위에서 실행한다.

```bash
python -m pip install numpy==1.26.4
python -m unittest discover -s tests -v
python audit.py
python compare.py
```

테스트는 각 조건의 답 변경과 정답 수, 이미지 쌍 정답률, 마지막 토큰의 반응 지표, 데이터 분할과 통계 구간을 다시 계산한다. 이 경로에서는 모델을 불러오지 않는다. `compare.py`는 비교 JSON 두 개를 새로 쓴다.

## 2. GPU에서 모델을 다시 실행

실측 환경은 Linux, Python 3.10, RTX 3070 Laptop 8 GB, PyTorch 2.1.2+cu121이다. 아래 예시는 CUDA 12.1과 nvcc, Git이 있는 환경을 가정한다. 홈 디렉터리에 다음 세 프로젝트를 나란히 둔다. 기존 체크아웃에 변경 사항이 있으면 별도의 환경을 사용한다.

```bash
cd ~
git clone https://github.com/Minjea31/Visual-Sensitivity-PTQ.git
git clone https://github.com/Minjea31/TinyLLaVA-PruneQuant.git
git -C TinyLLaVA-PruneQuant checkout 6715f419d46fc4098c26285eb059bfecb6858616
git clone https://github.com/Minjea31/Replicate-PTQ.git
git -C Replicate-PTQ checkout 2c41edb6a765d24bc60f93115d87c2d0e1e9e541
cd Visual-Sensitivity-PTQ
python3.10 -m venv .cache/venv
source .cache/venv/bin/activate
export VSP_PYTHON="$VIRTUAL_ENV/bin/python"
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
mkdir -p ../Replicate-PTQ/.cache
nvcc -arch=sm_86 --fmad=false -shared -Xcompiler -fPIC ../Replicate-PTQ/kernels/round.cu -o ../Replicate-PTQ/.cache/rptq.so
python prepare.py
bash experiment.sh
bash summarize.sh
```

- GPU에 따라 `sm_86`을 변경한다. 이 커널은 보정 중 정수 코드를 계산한다. 추론에서는 복원한 가중치를 사용한다.
- `prepare.py`는 모델 두 개와 POPE random을 내려받는다. 기존 모델 폴더는 그대로 사용하므로 불완전한 다운로드는 먼저 점검한다. `experiment.sh`는 VQAv2 압축 파일과 평가 이미지 1,000장을 추가로 내려받는다. 다운로드와 캐시를 위해 수십 GB의 여유 공간을 권장한다.
- `compat/common.py`는 외부 로더의 사용자별 환경 경로 검사를 분리한다. `env.sh`에서 프로젝트 경로를 지정한다. 새 셸에서는 VSP_PYTHON을 다시 지정한다.
- 재실행은 results 아래 같은 이름의 파일을 덮어쓴다. 원본과 대조하려면 별도 복제본에서 실행한다. 하드웨어와 라이브러리에 따라 0 부근의 판정이 달라질 수 있다.
- POPE 특징과 VQAv2 이미지가 이미 있으면 `bash resume.sh`로 재개한다. 이전 실행의 점수와 은닉 상태가 모두 있는 조건을 건너뛴다. 모델과 설정을 바꾸면 캐시를 분리한다.
- GPU 실행 경로는 준비된 로컬 모델과 이미지에서 검증했다. 네트워크를 통한 새 환경 전체 설치는 별도 검증이 필요하다.

## 3. 데이터와 구현 출처

| 항목 | 버전과 역할 |
|---|---|
| [TinyLLaVA](https://huggingface.co/bczhou/TinyLLaVA-1.5B) | e1fe1743 · 언어 모델과 projector |
| [SigLIP](https://huggingface.co/bczhou/TinyLLaVA-1.5B-SigLIP) | 0a95c431 · 별도 vision tower |
| [TinyLLaVA-PruneQuant](https://github.com/Minjea31/TinyLLaVA-PruneQuant) | 기존 TinyLLaVA 로더와 입력 전처리 |
| [Replicate-PTQ](https://github.com/Minjea31/Replicate-PTQ) | signed grid, GPTQ 순차 반올림, pooled 구현 |
| [POPE](https://github.com/RUCAIBox/POPE/tree/08d957b917e5a378a2f99d35b6293c536a66298b) | COCO random · 분할 seed 82, 평가 쌍 seed 451 |
| [VQAv2](https://visualqa.org/download.html) | val2014 complementary pairs · seed 873, 정답 동의 8/10 이상 |
| [COCO](https://cocodataset.org/#termsofuse) | val2014 이미지. 사용 조건은 원작자별로 다르다. |

모델과 원본 사진은 저장소에 포함하지 않았다. VQAv2 질문과 주석은 [VQA 데이터 이용 조건](https://visualqa.org/download.html)을 따른다. 결과 파일에는 선택한 질의와 정답, 식별자, 모델 점수 및 요약 통계가 포함된다. 외부 구현과 가중치는 각 배포처의 라이선스를 따른다. 구성은 [GPTQ](https://github.com/IST-DASLab/gptq)의 모델별 실행 진입점과 [AWQ](https://github.com/mit-han-lab/llm-awq)의 실행 스크립트 및 그림 배치를 참고했다.

후속 356장 평가는 GPU 실험 후 `bash extension.sh`로 실행한다. 이어서 `bash finalize.sh`로 보고서와 그래프를 갱신한다.
