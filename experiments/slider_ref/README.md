# 참고 슬라이더 조사 (2026-11-17)

`D:/AI/#shared/models/lora/moss` 의 참고 슬라이더(Breasts v2·Thighs2·Abs·Hips·Waist·Weight)와 우리 슬라이더(tg_A-05·gap2·fiz·fiz3·aitool·4Rgap)를 비교한다. 요약은 `../../CLAUDE.md` 의 "참고 슬라이더 6개 조사 2차".

- 가중치(CPU/GPU 아무 쪽): `hdr.py`(키·모양), `w1.py` → `w1.json` → `w2.py`·`w4.py`(= `weights.txt`), `w3.py`(down 초기값 공유·up 열 구조)
- 반응 시험(GPU, sd-scripts venv 파이썬으로 저장소 루트에서): `f1.py`(bf16, 잡음이 커서 참고만) → `mk_f3.py` 가 `f3.py`(fp32)를, `mk_f5.py` 가 `f5.py`(±배율, 홀수·짝수 성분, q·k / v·o 변형)를 만든다. 결과 `f3.json`·`f5.json`, 표는 `response_fp32.txt`·`odd_even_fp32.txt`(`f2.py`·`f6.py` 출력)
- 처음 실행하면 같은 폴더에 `te.pt`(프롬프트 인코딩)·`x0.pt`(원본 그림 잠재)를 만든다. LoRA 목록은 `f1.py` 의 `LORAS`, 변형은 `mk_f5.py` 의 `VARIANTS`
