<p align="center">
  <img src="assets/cover.svg" alt="Visual Sensitivity PTQ — 같은 질문, 두 이미지, 하나의 양자화 모델" width="100%">
</p>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10-315694?style=flat-square)](requirements.txt)
[![Torch](https://img.shields.io/badge/PyTorch-2.1.2-C94B32?style=flat-square)](requirements.txt)
[![Model](https://img.shields.io/badge/TinyLLaVA-1.5B-007C70?style=flat-square)](https://huggingface.co/bczhou/TinyLLaVA-1.5B)
[![Evaluation](https://img.shields.io/badge/평가-Yes%20%2F%20No-23394F?style=flat-square)](docs/method.md)

**[실험 설계](docs/method.md)　·　[한국어 보고서 다운로드](https://raw.githubusercontent.com/Minjea31/Visual-Sensitivity-PTQ/main/docs/report.html)　·　[재현 가이드](docs/reproduction.md)　·　[문항별 결과](results/)**

</div>

## 같은 질문에 사진만 바꾸면 4비트 모델은 어떻게 답할까?

TinyLLaVA에 “사진에 자전거가 있나요?”라고 묻는다. 두 사진 중 한 장에만 자전거가 있다면 모델은 사진에 따라 답을 바꿔야 한다. 이 실험에서는 양자화 후 **답이 바뀐 문항**, **두 장을 모두 맞힌 쌍**, **이미지에 반응하는 방향**을 추적한다.

> **POPE에서 4비트 반올림 후 정답 수는 3개 줄었다.** 실제로 답이 바뀐 문항은 81개였다. 기존 정답 42개를 놓치고 오답 39개를 새로 맞혔다.

**후속 356장에서도 Paired GPTQ의 점수 MSE는 기본 GPTQ보다 24.3% 낮았다.** 정답률 차이는 −0.016%p로, 정확도 개선은 확인되지 않았다. [후속 실험](results/extension_comparison.json)

## 01　비트 수를 줄이면 어디서 차이가 날까?

POPE random 452장에 이미지당 6문항을 평가했다. 문구가 같고 정답이 반대인 765쌍은 따로 집계했다.

| 방법 | 문항 정답 | 정확도 | FP16과 다른 답 | 두 장 모두 정답 | 방향 cosine |
|:--|--:|--:|--:|--:|--:|
| FP16 | 2,448 | 90.27% | 0 | 603 | 1.000 |
| RTN8 | 2,447 | 90.23% | 3 | 602 | 1.000¹ |
| RTN4 | 2,445 | 90.15% | 81 | 604 | 0.939 |
| RTN3 | 2,372 | 87.46% | 240 | 568 | 0.727 |

¹ RTN8의 반올림 전 cosine은 0.99973이다. 마지막 프롬프트 위치에서 두 이미지의 은닉 상태 차이를 구하고, FP16과의 방향 유사도 중앙값을 표시했다.

[POPE 표 원본](results/pope_summary.json) · [블록별 지표 CSV](results/layer_metrics.csv)


### VQAv2에서도 비교하기

정답 동의가 8명 이상인 공식 보완 쌍 500개를 골랐다. POPE에서 사용한 사진은 제외했다.

| 방법 | 정답 / 1,000 | 두 장 모두 정답 / 500 | FP16과 다른 답 |
|:--|--:|--:|--:|
| FP16 | 731 | 235 | 0 |
| RTN8 | 727 | 231 | 6 |
| RTN4 | 755 | 262 | 78 |
| RTN3 | 622 | 124 | 147 |

![비트 수와 블록 깊이에 따른 이미지 반응 방향 변화](assets/response.png)

RTN4는 FP16보다 +2.4%p 높았다. 쌍 단위 bootstrap 95% 구간은 +0.8~+4.0%p다. POPE에서는 같은 방향이 나타나지 않았다.

[VQAv2 평가 결과](results/vqa_summary.json)

## 02　사진 쌍을 이용하면 GPTQ가 개선될까?

같은 질문에 답이 반대인 사진 8쌍을 보정에 사용했다. **Paired**는 두 사진에서 얻은 텍스트 위치의 활성화 차이를 GPTQ의 입력에 추가한다. **Shuffled**는 No 쪽을 한 칸씩 밀어 짝을 바꾼다. 비교군 모두 같은 16장을 사용한다.

![세 보정 시드에서 나타난 점수 MSE와 오차 분해](assets/paired.png)

첫 96장, 576문항, 132쌍에서 보정 시드 세 개의 결과를 평균했다. 점수는 Yes와 No의 logit 차이다. MSE는 FP16 점수와 가까울수록 작아진다.

| 방법 | 정확도 ↑ | 쌍 정답률 ↑ | 점수 MSE ↓ | 중심 MSE ↓ | 차이 MSE ↓ |
|:--|--:|--:|--:|--:|--:|
| RTN4 | 90.45% | 78.03% | 0.2489 | 0.1554 | 0.0763 |
| GPTQ | 90.28% | 78.28% | 0.2112 | 0.1606 | 0.0645 |
| Shuffled | 90.16% | 78.28% | 0.2021 | 0.1574 | 0.0724 |
| Paired | 90.68% | 79.55% | 0.1728 | 0.1183 | 0.0738 |
| Pooled¹ | 90.45% | 78.79% | 0.1869 | 0.1449 | 0.0624 |

¹ Pooled는 별도 구현과 damping을 사용했다. 점수 MSE는 전체 문항, 중심과 차이 MSE는 132쌍에만 적용했다.

**Paired의 점수 MSE는 GPTQ보다 18.2% 낮았다.** 두 사진의 점수가 함께 움직이는 오차가 줄었다. 반면 두 사진 간의 점수 차이 오차는 커졌다. 정확도 변화는 +0.41%p이고 이미지 단위 95% 구간은 −0.29~+1.10%p였다. 시드별 정답 수 차이는 +8, −4, +3이었다.

[시드별 결과](results/pilot_summary.json) · [통계 비교](results/pilot_comparison.json) · [수식과 대조군 설계](docs/method.md)


### 나머지 356장에서도 같은 결과가 나올까?

보정 이미지, 시드, 가중치를 그대로 유지하고 2,136문항으로 확대했다. 전체 765쌍 중 양쪽이 후속 표본에 속하는 472쌍을 비교했다.

| 방법 | 정확도 (%) | 쌍 정답률 (%) | 점수 MSE | 중심 MSE | 차이 MSE |
|:--|--:|--:|--:|--:|--:|
| gptq4 | 90.2622 | 79.0960 | 0.2056 | 0.1608 | 0.0581 |
| paired4 | 90.2466 | 79.1667 | 0.1557 | 0.1149 | 0.0549 |

Paired에서 GPTQ를 뺀 정확도 변화는 **-0.02 [-0.41, +0.37]%p**, 점수 MSE 변화는 **-0.0499 [-0.0564, -0.0433]**였다. 대괄호는 시드 3개를 고정하고 이미지 단위로 10,000번 복원추출한 95% 구간이다. 이 표본은 앞서 RTN 분석에 사용했다.

![첫 실험과 후속 실험에서 관측한 차이 및 95% 구간](assets/replication.png)

[후속 결과와 보정 시드별 수치](results/extension_comparison.json)

## 03　한 개의 상수로 보정할 수 있을까?

POPE 사진을 다섯 묶음으로 나눈 뒤 네 묶음에서 FP16과 RTN4의 평균 점수 차이를 구해 나머지 묶음에 더했다. 점수 MSE가 0.2511에서 0.1388로 줄었고, 정답은 2,445개에서 2,456개로 늘었다. 정확도 변화의 95% 구간은 −0.07~+0.88%p였다.

![사진 쌍의 중심·차이 오차와 보정 이미지 수에 따른 변화](results/pope_offset.png)

[5-fold 보정](results/offset.json) · [보정 이미지 수 실험](results/budget.json) · [오차 분해](results/breakdown.json)

POPE에서 얻은 RTN4 보정값을 VQAv2에 그대로 적용하면 정답 수는 755개에서 719개로, 점수 MSE는 0.4907에서 0.3511로 변했다. [데이터셋 간 보정 결과](results/gpu_transfer.json)

## 결과 읽기

GPU 없이도 다음 명령으로 공개 점수를 검산할 수 있다.

```bash
python -m pip install numpy==1.26.4
python -m unittest discover -s tests -v
```


- [한국어 HTML](docs/report.html)은 다운로드 후 브라우저에서 연다. 사진 원본은 COCO 링크로 연결한다.
- [run.py](run.py)에서 보정 표본 선정과 양자화, [analyze.py](analyze.py)에서 은닉 상태와 정답 변화, [compare.py](compare.py)에서 통계 비교를 확인할 수 있다.
- [재현 가이드](docs/reproduction.md)에 환경, 의존 저장소, 데이터 출처, 실행 순서를 정리했다.

**실험 범위**　TinyLLaVA-1.5B 한 모델에서 Decoder의 7개 투영 행렬에만 그룹 크기 128을 적용했다. 복원한 가중치로 Yes와 No 중 하나를 고르는 평가다. 공식 자유 생성 점수, 실제 INT4 추론 속도, 다른 모델에서의 성능은 측정하지 않았다.
