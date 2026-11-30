## 실험: 리사이즈·VAE 눈 확인 (`experiments/resize_check/`, 2026-10-31)
- `make_samples.py` 는 학습 코드(`select_bucket`, `trim_and_resize_if_required`)로 원본·지금 설정·kohya 방식·VAE 복원 비교 이미지를 `out/` 에 만든다. VAE 는 CPU, 낮은 우선순위라 학습 중에도 돌릴 수 있다. 캐시 파일 이름의 `WxH` 는 버킷이 아니라 원본 크기이고, 실제 크기는 npz 내부 키 `latents_{H}x{W}`(latent 단위)에 있다.
- `*_nearest_2x` 폴더는 `D:\AIprogram\pixel_preserving_upscaler` 의 결과다(1.26MP 미만을 정수 2배 nearest, fable 98장 전부 확인). `out/` 샘플의 "원본" 열은 진짜 원본이 아니라 이 2배 이미지다. 2×2 블록은 학습 때 리사이즈되지 않아야 유지되므로 `bucket_no_upscale = true` 이고 면적이 `resolution²` 이하일 때만 보존된다. `resize_interpolation = "nearest"` 는 배율이 비정수라 픽셀 폭이 불균일해져 답이 아니다.
- 사용자의 kohya 설정은 대부분 `bucket_no_upscale = true`, 간격 32 또는 64, `min_bucket_reso = 64`.
- 2026-10-31 결정: 학습 결과를 본 사용자가 `resolution = 1024` 유지, `bucket_no_upscale = true` 기본으로 결정했다. 간격은 기본값 64 유지.
- fable 98장 측정(1024, `BucketManager`): 확대 사용은 버킷 12종·확대 25장·잘림 평균 2.97%/최대 6.31%. 업스케일 안 함은 전부 확대 0장·원본 크기 유지 20장이고 간격 64 는 27종·2.51%/11.20%, 32 는 44종·1.29%/6.14%, 16 은 61종·0.61%/2.98%.

## 실험: ConvRot INT8 vs BF16 LoRA 학습 (`experiments/int8_ab/`, 2026-10-30, RTX 5090)
- `run_exp.py`(학습 A bf16 s42 / B int8 s42 / C bf16 s1234 + 생성), `analyze.py`(속도·loss·ΔW·PSNR·그리드). 데이터: 코타로 302장 복사본.
- 속도: 튜닝 후 bf16 2.09 s/step → int8 1.84 s/step (약 12% 빠름). 단 Triton autotune 이 (m,n,k)마다 돌아 버킷 19개 데이터셋에서 첫 100스텝이 5.5 s/step → 604스텝 전체는 int8 이 더 오래 걸림(28.7분 vs 23.5분).
- VRAM 최대치는 둘 다 약 16GB(시작 시 TE 캐시 단계가 결정). 32GB 에서는 int8 의 VRAM 이득이 의미 없음.
- 품질: 에포크 평균 loss 동일(0.324/0.332 vs 0.325/0.334), ΔW 코사인 A~B 0.39 > A~C 0.27, 이미지 PSNR A~B ≈ A~C → int8 영향은 학습 시드 차이보다 작다. 그리드상 차이 없음.
- **bf16 병합 함정(GPU-003)**: `moss_image_minimal_inference.py --lora_weight` 를 bf16 원본에 쓰면 ΔW 의 14~59% 만 남아 LoRA 가 약하게 보인다. 학습 결과 평가는 `--convrot_int8` 병합 경로나 학습 중 샘플로 할 것.
- autotune 비용은 첫 실행 약 538초(버킷 19개, 버킷당 약 28초). `TRITON_CACHE_AUTOTUNING=1` 이면 결과가 디스크(~/.triton/cache)에 남아 다음 실행부터 생략(마이크로벤치 5.1s → 0.3s). `train_moss.bat`·`moss_ui.py` 가 기본으로 켠다.
- 7000/12000스텝 환산: 스텝당 0.25초 절약 → 첫 실행 약 20/42분, 캐시 후 약 30/51분 단축 (bf16 4.0/6.9시간 기준).
- 실제 학습 추가 측정(2026-10-31, 1024, gradient checkpointing, 안정 구간): bf16 배치 4 는 이미지당 2.05초, DiT INT8 배치 2 는 1.75초(약 15% 빠름). 처음 100스텝은 튜닝으로 5.48 s/step 이라 tqdm 평균과 남은 시간이 한동안 실제보다 크게 나온다.
- Krea 2(ai-toolkit)와 비교할 때는 스텝 시간을 그대로 비교하지 말 것. Krea 기록은 전부 256~1024 혼합 해상도라 1024² 환산이 필요하고, 환산하면 MOSS 가 느리지 않다.
- 같은 시드여도 B 의 스텝별 loss 가 첫 스텝부터 다름 → int8 경로가 RNG 소비를 바꾸는 듯. 스텝별 loss 직접 비교는 의미 없음.

