# TI2V-Zero와 normalized ST-JEPA-SCORE 비교

이 실행 경로는 [TI2V-Zero (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Ni_TI2V-Zero_Zero-Shot_Image_Conditioning_for_Text-to-Video_Diffusion_Models_CVPR_2024_paper.html)의
[공식 구현](https://github.com/merlresearch/TI2V-Zero)을 baseline으로 사용한다.
기존 루트 디렉터리의 demo, diffusion 수정본과 `energy/jepa_score.py`는 보존하며
새 비교 실행 경로에서 import하지 않는다.

## 재현 기준

- 공식 소스 commit: `4a89bef542d573cff15a61444d6a013bb7af7e61`
- ModelScope checkpoint revision: `be1226886fc784c82239d75da687258d78cfd3bd`
- `pti2v_baseline/`의 UNet, VAE, DDIM, resampling 코드는 공식 버전이다.
  `diffusion.py`의 util import만 package-relative로 변경했다.
- CLIP embedder class는 공식 소스에서 그대로 추출했다. ModelScope의 registry/frontend를
  작은 loader로 대체했으며 모델 구조, checkpoint, encoding 및 sampling 연산을 유지했다.
- V-JEPA2와 함께 실행하기 위해 PyTorch 2.6 환경을 사용한다. 원 저장소의 PyTorch 1.13
  환경이나 논문의 전체 벤치마크 수치를 재현했다는 의미는 아니다.
- VAE checkpoint의 과거 Lightning 메타데이터 때문에 loader에서 원래 PyTorch1.13의
  `weights_only=False` 동작을 명시한다. 고정 revision의 파일 해시 확인 후 VAE tensor만
  추출해 strict load하며, vendored VAE 모델 소스 자체는 변경하지 않는다.
- 공식 demo 설정: 256×256, 16프레임, DDIM 10 outer steps, resample_iter 4,
  CFG 9, DDPM initialization, repeat-and-slide. seed는 비교 양쪽에서 42로 고정한다.
- 모델 및 입력·소스 해시는 각 결과의 `experiment.json`에 기록한다.

## 환경과 가중치

기존 VideoREPA 환경과 GPU 0·3 작업을 수정하지 않는다. PTI2V는 물리 GPU 2를 사용한다.

```bash
cd /home/jm.lim/PTI2V
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-pti2v.lock
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/download_weights.py
```

V-JEPA2는 현재 서버의 다음 파일을 읽기 전용으로 재사용한다.

- source: `/home/jm.lim/VideoREPA/ckpt/vjepa2-source`
- EMA ViT-L checkpoint: `/home/jm.lim/VideoREPA/ckpt/vjepa2-vitl.pt`
- source revision: `204698b45b3712590f06245fbfba32d3be539812`

다른 서버에서는 `--vjepa-source`, `--vjepa-checkpoint`를 지정한다. 기존 PTI2V의
torch.hub ViT-G loader를 사용하지 않는다.

## 비교 실행

```bash
.venv/bin/python scripts/compare_ti2v.py \
  --image examples/northern_lights_sd.jpg \
  --prompt "A mesmerizing display of the northern lights in the Arctic." \
  --output runs/northern_lights_st_jepa \
  --seed 42 --frames 16 --ddim-steps 10 --resample-iter 4
```

`--image`, `--prompt`를 바꾸면 같은 입력과 seed의 baseline/guidance 쌍을 생성한다.
CLIP의 77-token 제한을 초과하면 조용히 잘라내지 않고 오류를 낸다.
입력은 RGB 변환, 공식 center crop, 256px resize를 거친다.
GPU 2가 사용 중이면 다른 프로세스를 종료하지 않고 실행을 중단한다.

실제 모델의 zero-guidance 검증에는 짧은 설정을 사용한다. 아래는 성능 평가용 영상이 아니다.

```bash
.venv/bin/python scripts/compare_ti2v.py \
  --image examples/northern_lights_sd.jpg \
  --prompt "A mesmerizing display of the northern lights in the Arctic." \
  --output runs/native_validation --frames 2 --check-zero
```

`--check-zero`는 별도의 strength=0 경로를 실행해 baseline과 출력 tensor 및 CPU/CUDA RNG
해시가 같은지 검사한다. 모든 비교에서 입력 첫 프레임 보존과 baseline/guidance의 난수 상태도 검사한다.
완료된 조건은 설정·소스·파일 해시가 일치하면 재사용한다. 미완료 조건은 보존 후 처음부터 재생성한다.

## Physical guidance 정의와 TI2V 이식

동기는 pretrained spatiotemporal manifold에 대한 정합성과 implicit density 정보의 활용이다.
점수는 JEPA-SCORE에서 영감을 받은 random-subspace log-volume proxy이며,
실제 데이터 확률 밀도나 전체 Jacobian spectrum의 정확한 복원으로 해석하지 않는다.

VideoREPA의 `st_jepa_score.py`를 동일한 바이트로 복사해 사용한다.

\[
\bar g(x)=\operatorname{concat}_t(\operatorname{mean}_{space} H_t)/\sqrt{T'},
\quad E(x)=-\frac1{2K}\log\det(Q^\top Q+\epsilon I).
\]

- K=8, input perturbation RMS=.01, central finite difference, epsilon=1e-6.
- 고정 unit-L2 Gaussian directions, probe seed=20261203.
- FP32 encoder/decoder/gradient, FP64 Gram 및 Cholesky solve.
- analytical dE/dQ와 sequential recomputation. Frozen model parameters.
- V-JEPA2 입력 16×256×256, ImageNet normalization, spatial mean 후 temporal concatenation.
- logdet, eigenspectrum, trace, scale/normalized-spectrum 분해 및 s=0 처리 유지.
- Predictor, rollout, 추가 loss, candidate selection, line search를 사용하지 않는다.

TI2V-Zero는 15프레임을 조건으로 새 프레임 하나를 예측한다. Energy의 입력은
**현재 조건인 실제 RGB 15프레임 + clean latent를 decode한 새 프레임**이다.
조건 프레임은 미분 대상에서 제외하고, 새 프레임의 clean latent에만 gradient를 전달한다.
VAE scaling factor .18215를 정확히 한 번 해제한다.

\[
z_{new}^*=z_{new}-.01\,\mathrm{RMS}(z_{new})
\frac{\nabla_{z_{new}}E}{\mathrm{RMS}(\nabla_{z_{new}}E)+10^{-8}}.
\]

RMS는 수정 가능한 **새 프레임 latent**에서 계산한다. 기존 조건 latent의 denoising
경로는 바꾸지 않으며, 출력 영상의 첫 프레임도 보존한다. Denoiser backward는 없다.
보정한 clean prediction은 공식 DDIM이 epsilon으로 다시 변환해 native update에 사용한다.
Step 직후 noisy latent를 clean latent로 덮어쓰지 않는다.

### 적용 빈도

- 10 outer steps: index `[5,6,7,8,9]`.
- 50 outer steps: index `[25,30,35,40,45]`.
- 각 outer step에는 resample_iter+1번 DDIM 호출이 있다. Guidance는 **마지막 호출에만** 적용한다.
- 새 프레임당 5회이므로, 입력 1장+신규 15장으로 구성된 16프레임 영상에서는 **총 75회**이다.
- CogVideoX에서 사용한 영상당 총5회와 계산 예산이 같지 않다.
- 보정 후 에너지가 증가해도 취소/크기 조절하지 않고 전후 값을 모두 저장한다.

## 출력

- `baseline/video.mp4`, `physical_guidance/video.mp4`
- `comparison.mp4`: 좌 baseline / 우 guidance, 브라우저 재생 가능한 H.264
- `frames.jpg`: 최대7개 시간 위치의 비교
- `index.html`: 영상 player
- 각 조건 `video.pt`, `manifest.json`, `guidance_summary.json`
- guidance의 `guidance.jsonl`: 프레임/step/timestep, 전후 Energy·spectrum, gradient/RMS/시간/메모리
- `final_mp4_energy.json`: 최종 MP4의 primary20261203/independent20261204 probe 평가
- `comparison.json`: 실행 시간, 첫 프레임 일치, 프레임별 픽셀 변화, Energy 변화
- `experiment.json`, `status.json`: 설정·provenance·진행 상태

독립 probe는 생성에 사용하지 않는다. Energy 감소나 픽셀 변화는 물리적 개선의 증거가 아니다.
이 runner는 VideoCon-Physics PC/SA 평가를 실행하지 않는다. 영상 재생에 의한 정성 검토도 별도로 필요하다.

## 테스트

```bash
.venv/bin/python -m unittest discover -s tests -v
```

CPU 테스트는 native DDIM 식, guidance 호출 위치/횟수, zero/identity 출력·RNG 일치,
analytical/recomputed gradient, 방향미분, spectrum 분해를 확인한다.
실제 checkpoint에서의 검증 상태와 결과는 `validation_report.json`을 확인한다.
