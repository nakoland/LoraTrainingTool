# my_moss — MOSS-Image LoRA 학습 개인 작업 폴더

sd-scripts(kohya-ss) 저장소 안의 개인 폴더. `.git/info/exclude` 로 git 에서 제외돼 있다.
학습 스크립트·문서는 저장소 루트(`moss_image_train_network.py`, `docs/moss_image_train_network.md`).

배포판은 별도 저장소 `O:\Ai\training\tool\LoraTrainingTool`(github.com/nakoland/LoraTrainingTool, 공개)이다. 여기 코드를 복사해 개인 경로를 뺀 것이고, sd-scripts 는 저장소 안의 `sd-scripts/` 로 설치된다(`ROOT` 가 다르다). 이 폴더를 고쳐도 배포판에는 자동으로 들어가지 않는다. 옮길 때는 개인 경로·이름·`이 PC` 표현이 없는지 확인한다. 배포 커밋 이메일은 `nakoland@users.noreply.github.com` 이다.


## 실행 방법
- 앱 창(기본): `moss_app.bat`(pywebview + WebView2, 같은 프로세스에서 `moss_ui` 서버). 브라우저용 `moss_ui.bat` → http://127.0.0.1:7865. 콘솔 학습 `train_moss.bat [cfg.toml] [추가 인자]`(UI 와 같은 `moss_train.py`).
- 시험 서버는 다른 포트(7866·7867). 사용자가 학습 중이면 상태·대기열·중지·알림 파일을 scratch 경로로 바꾼 격리 서버로 띄운다(안 하면 실제 학습에 붙고 대기열이 다음 학습을 시작할 수 있음).
- `--show_timesteps console` 은 모델 로드 없이 1분 안에 끝남 → UI 실행기 시험용. `--show_timesteps` 는 데이터셋 생성 전에 끝나므로 버킷 확인은 `config_util.generate_dataset_group_by_blueprint` 직접 호출.

## 상세 문서 (자동 로드 안 됨, 해당 주제를 건드릴 때 읽는다)
| 파일 | 내용 |
|------|------|
| `docs/notes/architecture-files.md` | 파일별 역할 표(moss_*.py, 설정·상태·캐시 파일, 알림·PC 끄기·연속 학습·마스크·DOP·캡션 셔플·저장 범위 등) + 기능별 시험 기록 |
| `docs/notes/ui-html.md` | `moss_ui.html` 화면 구조(탭 10개, 스튜디오·에포크 비교·히트맵, 이미지 처리, 모니터, 결과 탭, 헤더 등) |
| `docs/notes/ui-py.md` | `moss_ui.py` 구조(점검 `analyze`, TrainRunner, 중지·이어하기, 남은 시간, 저장·불러오기) |
| `docs/notes/cautions.md` | 주의사항(로그 파싱, sd-scripts 설정 제약, compile·FA2·Muon·INT8 실측, 터보 샘플, GPU 진단) |
| `docs/notes/slider.md` | 슬라이더 LoRA(`moss_slider.py`) 설계·실험·실패 분석·참고 슬라이더 조사 |
| `docs/notes/fizgig.md` | Fizgig 참고 기능 적용·비교 |
| `docs/notes/experiments.md` | 리사이즈·VAE, ConvRot INT8 vs BF16 실험 |
| `docs/notes/repeated-mistakes.md` | 반복 실수 패턴 전체 표(경위 포함) |

## 구조 요약
- sd-scripts 저장소 루트의 `moss_image_train_network.py` 를 `moss_train.py` 가 상속(중단 저장·이어하기, 슬라이더 `SliderTrainer`). 추가 기능은 `moss_extras.py`(`ExtrasMixin`, `prepare_args`)에 모이고 `moss_masks`·`moss_dop`·`moss_shuffle`·`moss_save`·`moss_cache`·`moss_muon`·`moss_sampling`이 붙는다.
- UI: `moss_ui.py`(표준 라이브러리 HTTP 서버) + 단일 `moss_ui.html`. GPU 작업은 별도 프로세스(`moss_studio.py` 렌더, `moss_preview.py` 미리보기, `moss_automask.py`). 학습은 파일로 로그를 써서 UI 를 꺼도 죽지 않고 다시 붙는다.
- 설정: `moss_lora_32gb.toml`(학습)·`dataset.toml`·`prompts.txt`, LoRA 별 묶음은 `profiles/<이름>/`. 학습 종류(일반/슬라이더)는 설정 파일의 속성이다.
- 주석 보존 TOML 편집: `split_tables` → `toml_set` → `tomllib`+`toml` 검증 → 원자 저장. 숫자는 `{"raw": "1e-4"}` 로 받아 표기 유지.
- 점검 `analyze()` 는 화면의 지금 값(`/api/check`) 기준. 오류가 있으면 `/api/start` 가 409. 학습 코드가 인자를 바꾸는 곳(`assert_extra_args`·`prepare_args`) 뒤의 값으로 점검한다.

## 어기면 망가지는 규칙
- 새 `subprocess` 호출에는 `CREATE_NO_WINDOW`(pythonw 서버). 다른 venv 파이썬 자식은 `other_python_env()`(PYTHONHOME 물려짐, PROC-006).
- 새 API 경로·함수·CSS 클래스 이름은 만들기 전에 `grep` 으로 중복 확인(`/api/runs`·`list_runs`·`.pk` 이미 사용 중).
- 격자·썸네일 목록은 스크롤을 바깥 요소가 맡고 격자는 내용 높이로(UI-006). 시험은 실제 개수(수십~수백 장)로.
- 숫자 입력은 `spin` 형식(입력칸 안 화살표·휠·↑↓, −/+ 버튼 금지). 전체 화면 오버레이 닫기 버튼은 왼쪽 위(오른쪽 위는 앱 창 닫기와 겹침).
- 학습 로그 진행률은 tqdm `steps:` 를 `\r` 단위로 파싱, `(?<![A-Za-z_])(?<!Denoising )steps:` lookbehind 필수. 자식 환경에 `COLUMNS=160`.
- sd-scripts 설정 키는 추가 전에 `library/config_util.py` 스키마 확인(`recursive` 없음). TE 캐시에 저장되는 값(캡션 드롭아웃 등)은 바꿔도 캐시를 지우기 전엔 반영 안 됨.
- 컴파일한 모듈의 파이썬 숫자 속성을 바꾸는 기능은 compile 켠 채 실제로 돌려 본다(GPU-008, `specialize_float`). compile 속도는 모양 3가지 이상으로 잰다(한도 초과 시 조용히 eager).
- 학습 입력 파일을 만드는 코드는 경계값(빈 캡션·0장)으로 `generate_dataset_group_by_blueprint` 까지 돌려 본다.
- 시험 정리는 시험이 만든 항목만 지운다(공유 폴더 통째 삭제 금지 — 사용자의 비교 기록을 지운 적 있음). 시작 전 설정·데이터셋 파일 해시를 적어 끝에 비교.
- 화면 시험에서 그림을 가릴 때는 `opacity: 0`(`visibility: hidden` 은 포인터 이벤트도 막음). 접힌 칸은 펼친 뒤 채운다. 휠은 Playwright `page.mouse.wheel`.
- 백슬래시가 든 파이썬 수정 스크립트는 Bash heredoc 대신 Write 로 파일을 만들어 실행.
- 사용자에게 쓰는 숫자(남은 시간 등)는 빠진 항목(샘플 시간)까지 재서 넣고, 실제 로그를 흘려 검증.
- 사용자 관찰로 기능을 넣기 전에 가중치(‖ΔW‖)·반응으로 먼저 확인. 슬라이더 자료는 +·− 방향과 사용자 예시 쌍과의 같은 종류 변화부터 확인. LoRA 반응은 fp32 로 잰다.

## 자기개선 워크플로 (필수)
코드만 봐서는 알 수 없고 다시 겪을 만한 것만 기록한다. 덧붙이기보다 기존 항목을 고친다. 상한 1만 자.
- 특정 파일 전용 설계·함정 → `.claude/rules/<주제>.md`(`paths:`), 경위·실측·이력 → `docs/notes/<주제>.md` (CLAUDE.md 에는 한 줄 요약·경로만)
- 반복된 실수 → 아래 표에 한 줄(상세는 `docs/notes/repeated-mistakes.md`)

## 반복 실수 패턴
| 패턴 | 원인 | 예방책 |
|------|------|--------|
| 진행률이 엉뚱한 값(1562/1562·6/30) | `steps:` 정규식이 `timesteps:`·`Denoising steps:` 에 매칭 | lookbehind. 파서를 고치면 실제 로그로 `total` 분포 확인 |
| 새 엔드포인트 404 / 두 번째 서버가 뜸 | Windows `SO_REUSEADDR` 가 이중 바인딩 허용 | `allow_reuse_address = False`, 시험은 다른 포트 |
| 새 CSS 가 안 먹거나 크기가 이상 | 기존 클래스와 이름 충돌, 명시도 동률이면 뒤 규칙이 이김 | 만들기 전 grep, 두 클래스로 덮고 `getComputedStyle` 확인 |
| 흉내 시험은 통과했는데 실제로는 동작 안 함 | 시험 값이 실제 생산자 출력 모양과 다름(전체 경로 vs 파일 이름) | 실제 생산자가 보내는 값 모양 그대로 넣고 받는 쪽은 관대하게 |
| 비동기 응답·시작 순서로 엉뚱한 설정이 보임 | 설정을 읽기 전에 화면을 열고 늦은 응답이 덮음 | 설정을 읽은 뒤 열고, 응답 반영 전 요청 때 키와 지금 키 비교 |
| 점검은 통과했는데 학습이 시작 단계에서 멈춤 | 점검이 파일 값만 보고 학습 코드가 바꾸는 인자·sd-scripts 의 빈 파일 처리 차이를 놓침 | 학습 코드가 바꾼 뒤 값으로 점검, 경계값으로 데이터셋까지 생성 |
| 학습 종류를 플래그로 뒤집자 일반 설정의 프롬프트·DOP 가 따라옴 | 성격이 다른 작업을 같은 파일의 플래그로 구분 | 설정 파일 단위로 나누고 종류별 기본값에서 시작 |
