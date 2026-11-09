# my_moss — MOSS-Image LoRA 학습 개인 작업 폴더

sd-scripts(kohya-ss) 저장소 안의 개인 폴더. `.git/info/exclude` 로 git 에서 제외돼 있다.
학습 스크립트·문서는 저장소 루트(`moss_image_train_network.py`, `docs/moss_image_train_network.md`).

배포판은 별도 저장소 `O:\Ai\training\tool\LoraTrainingTool`(github.com/nakoland/LoraTrainingTool, 공개)이다. 여기 코드를 복사해 개인 경로를 뺀 것이고, sd-scripts 는 저장소 안의 `sd-scripts/` 로 설치된다(`ROOT` 가 다르다). 이 폴더를 고쳐도 배포판에는 자동으로 들어가지 않는다. 옮길 때는 개인 경로·이름·`이 PC` 표현이 없는지 확인한다. 배포 커밋 이메일은 `nakoland@users.noreply.github.com` 이다.

## Architecture

| 파일 | 역할 |
|------|------|
| `moss_lora_32gb.toml` | 학습 설정 (`--config_file`). 섹션은 sd-scripts 가 평탄화하므로 가독성용 |
| `dataset.toml` | 데이터셋 설정 (이미지 폴더·해상도·버킷). 첫 `[[datasets]]` 만 UI 에서 편집 |
| `prompts.txt` | 샘플 프롬프트 (`--w --h --s --l --fs --d --n`) |
| `train_moss.bat` | 콘솔 실행기 (`train_moss.bat [cfg.toml] [추가 인자]`) |
| `moss_ui.bat` / `moss_ui.py` / `moss_ui.html` | 로컬 웹 UI (http://127.0.0.1:7865). 표준 라이브러리 HTTP 서버 + 단일 HTML |
| `moss_train.py` | UI 가 실행하는 학습 파일. `moss_image_train_network.py` 의 트레이너를 상속해 중단 저장과 이어하기만 더한다. `train_moss.bat` 은 원래 파일을 그대로 쓴다. 설정에 `slider = true` 면 `SliderTrainer`(= `moss_slider.SliderMixin` + 이어하기 트레이너) |
| `moss_slider.py` | 슬라이더 LoRA 학습. 프롬프트 방식(ai-toolkit `concept_slider`)과 그림 쌍 방식(`image_reference_slider`). 인자 `slider_*`, 설정 파일 `[slider]` 섹션 |
| `slider_pairs.py` | 그림 쌍 짝짓기(쌍 폴더 하나를 이름순 `natural_key` 로 늘어놓고 2장씩, `_mask` 그림은 뺌)·점검·마스크 합성(`render_pair`, 자동 마스크의 곡선 경계 `seam_path`, 경계 어긋남 `seam_score`)·쌍 제외/되돌리기(`move_pair`)·쌍별 마스크 설정(`pair_masks.json`, `effective_mask`)·그린 마스크 저장(`save_mask_file`)·묶음 생성·데이터셋 설정 (PIL 만 씀, UI 서버와 학습 파일이 함께 씀). `match_pairs` 는 모든 그림 크기를 읽어 22쌍에 약 1초라, 한 쌍만 필요하면 `pair_item` |
| `.slider_pairs/<output_name>/` | 학습 파일이 만든 [+ \| −] 묶음 그림·캡션·`dataset.toml`·`pairs.json`(입력 서명, 같으면 다시 안 만듦) |
| `output/*-state/` | 이어하기 상태 폴더(`model.safetensors`, `optimizer.bin`, `scheduler.bin`, 난수 상태, `train_state.json`). 중지 시 `<이름>-step00000057-state` |
| `moss_preview.py` | 자료 미리보기 작업 프로세스. UI 서버가 처음 쓸 때 venv 파이썬으로 띄운다(torch 사용, CPU 전용) |
| `.preview_cache/` | 미리보기 PNG(처리 후·VAE 후). 그림·크기·보간 방식의 해시가 이름이고 300개를 넘으면 오래된 것부터 지운다 |
| `ui_logs/preview_worker.log` | 작업 프로세스의 오류 출력 (시작할 때마다 새로 씀) |
| `profiles/<이름>/` | LoRA 별 설정 묶음: `<이름>.toml`, `<이름>_dataset.toml`, `<이름>_prompts.txt` (`save_profile`). 설정 파일은 서로의 사본을 가리킨다 |
| `ui_logs/train_*.log` | UI 로 실행한 학습의 전체 출력 (첫 줄에 실행 명령과 추가 인자) |
| `ui_logs/train_*_settings/` | 그 학습에 쓴 설정 toml·dataset toml·프롬프트 사본 (`snapshot_settings`). `train_moss.bat` 실행은 남지 않음 |
| `.moss_ui_state.json` | 실행 중 학습의 pid·생성 시각·로그 경로 (UI 재시작 시 다시 붙기) |
| `logs/<시각>/network_train` | TensorBoard 로그 (`loss/current`, `loss/average`, `loss/epoch_average`, `lr/unet`) |

### moss_ui.html 화면 구조 (가로 탭)
- 헤더(설정 파일·상태·저장/시작/중지) → 학습 중 진행 막대(`#topbar`) → 학습 종류 줄(`#modebar`: 일반 LoRA / 슬라이더 LoRA) → 가로 탭 8개(`#tabs`, Alt+1~8, 마지막 탭 기억) → `#main` 만 스크롤.
- 학습 종류는 설정 파일의 `slider`(브라우저가 아님)라 프로필과 함께 바뀌고 저장 안 됨 점이 찍힌다. `applyMode()` 가 `body.slider-mode`·`body.pair-mode` 와 탭 이름(`.tl`)을 바꾼다: 슬라이더면 데이터셋 → "슬라이더 자료", 미리보기 → "쌍 미리보기"(그림 쌍)·"바탕 그림 미리보기"(프롬프트). 다른 탭은 공통이다.
- 슬라이더 방식 기본값은 그림 쌍(`slider_method` 키가 없으면 pair: 화면 `sliderMethod()`, `analyze()`, `moss_slider` 인자 모두). 예전 프롬프트 방식 프로필 `moss261107_thigh_gap_test` 에는 `slider_method = "text"` 를 적어 두었다.
- 슬라이더 프리셋(`SLIDER_PRESETS`, 카드 맨 위 버튼 + `#sliderPresetNote`): 자세·체형(pair, σ 0.6~1.0, uniform) / 화풍·질감(pair, σ 0~0.6, uniform) / 전 구간(pair, σ 0~1, 사전학습 분포) / 프롬프트 방식(text, 배수 3). 타임스텝 분포(학습 설정 탭)도 바꾼다. 켜짐 표시는 `sliderPresetOn` 이고, 설정 파일에 없는 키는 빈 문자열로 오므로 `SLIDER_DEFAULTS` 로 비교한다. 방식이 바뀌면 `applySliderPreset` 이 다시 그린다.
- 그림 쌍 폴더 선택: 그림 쌍이어도 왼쪽 선택기(`#picker`)를 쓴다. 찾은 폴더 탭은 그림 쌍이면 `training` 대신 `slider`(`SLIDER_DIR_RE`, `sliders` 도 됨) 폴더 안의 그림 폴더를 찾는다(`/api/training_sets?kind=slider` → `find_training_sets(kind=)`, 캐시 키에 kind 포함, `setKind()` 와 `P.kind` 가 다르면 `renderPicker` 가 다시 찾음, 일반·프롬프트 슬라이더는 training). 폴더를 누르면 `renderPairDetail` 이 그림 수·쌍 수(홀수면 1장 남음)와 "이 폴더를 쌍 폴더로 설정"(`data-pkapply="pairdir"` → `applyPairDir`, 바로 저장)을 보여 준다. 지금 쌍 폴더에는 `pairSideBadge` 배지(저장값 `S.orig` 기준). (2026-11-08 a·b 두 폴더 방식에서 바꿨다.) 같은 폴더를 다시 고르면 설정이 그대로라 저장으로는 다시 읽히지 않으므로 `applyPairDir` 이 `reloadPairs()`(PP 비움 + `loadPairData` + `runCheck`)를 부른다. 그림 쌍 점검 카드의 "다시 읽기"(`data-pairreload`)도 같다.
- 매칭 미리보기(`pairMatchHtml`, `.pm-card`): 슬라이더 자료 탭에서 번호 · + 썸네일·이름·크기 ↔ − 썸네일·이름·크기, 홀수일 때 남는 그림(`leftover`). 데이터는 쌍 미리보기와 같은 `PP.data`(`loadPairData` → `refreshPairViews`). 줄을 누르면(`data-ppgo` = `index`) 쌍 미리보기 탭에서 그 쌍을 연다. 쌍 식별은 이름이 아니라 순번 `index` 다.
- 슬라이더 자료 탭: `sliderCardHtml()` 이 `CFG_GROUPS` 의 `slider` 항목 중 방식(`m`: text/pair/all)에 맞는 것만 그린다(`slider` 는 `m: "none"`, 반복은 `m: "schedule"` 로 학습 길이 카드에). 그림 쌍이면 폴더 선택기를 숨기고 `pairStatsHtml()`(저장된 설정 기준 짝 수)과 해상도·로더만 둔다. 방식 select 를 바꾸면 다시 그린다. select 는 `ol` 로 표시 이름을 준다.
- 쌍 미리보기(`PP`, `/api/slider_pairs`): 왼쪽 + 그림 목록, 오른쪽 나란히 / 차이 강조(`|+ − −| × 4` 를 캔버스로 계산). 샘플 배율 칸은 출력 탭 띠에 있다(`slider_out` 묶음).
- 쌍 제외(2026-11-09): 왼쪽 위 하위 탭 "쌍 미리보기 N / 제외됨 M"(`PP.view` = pairs/excluded, 선택은 `PP.sel`·`PP.selEx` 따로, `ppd()`·`ppSel()` 이 보기에 맞는 값). 오른쪽 "이 쌍 제외"·"쌍 폴더로 되돌리기" → `POST /api/slider_pair_move {config_path, index, names, restore}` → `slider_pairs.move_pair`. 두 그림과 이름(확장자 앞)이 같은 파일(캡션 등)·`_mask` 그림을 쌍 폴더 안 `excluded`(`EXCLUDE_DIR`)로 `os.replace` 한다. 화면이 본 두 이름과 다르면 409(목록이 바뀜), 옮길 곳에 같은 이름이 있으면 409, 도중 실패는 되돌린다. 되돌려 비면 `excluded` 폴더를 지운다. 제외 목록은 `excluded` 안을 같은 규칙으로 짝지은 것(`?excluded=1`, 마스크 없음)이다. 학습은 쌍 폴더 바로 아래만 읽으므로 따로 처리할 것이 없고, 묶음 서명이 바뀌어 다시 만들어진다. `EXCLUDED_DIRS` 에 넣어 폴더 판정은 skip, 찾은 폴더(`find_training_sets`)에서는 뺀다. 옮긴 뒤 다시 읽는 동안 옮겨진 그림을 그리지 않도록 선택을 비우고, 다시 읽은 뒤 같은 순번(다음 쌍)을 고른다.
- 쌍별 마스크 설정(2026-11-09): 쌍 미리보기 오른쪽 "이 쌍만"(`ovrHtml`): 전체 설정 따름 / 마스크 끔 / 자동(범위 위·아래 %, 마스크 밖 기준). 바꾸면 바로 `POST /api/slider_pair_override` → `slider_pairs.set_override` 가 쌍 폴더 `pair_masks.json`(키 = 쌍의 이름순 앞 그림 이름 소문자, `clean_override` 로 검증, 원자 저장 + PermissionError 재시도)에 쓴다. 규칙은 서버 `effective_mask` 와 화면 `pairEff` 가 같다: 끔이면 마스크 없음, 자동이면 전체 설정이 꺼져 있어도 그 범위로 쓰고, 마스크 파일이 있으면 범위 대신 파일. 쌍을 제외·복귀하면 설정도 `excluded/pair_masks.json` 으로 함께 옮긴다. 숫자 칸은 `spin` 형식이고 화면 전용 칸은 `LOCAL_SPIN` 에 등록한다(`spinValue` 가 먼저 본다). 묶음 서명은 쌍마다 `effective_mask` 결과와 그때 쓰는 마스크 파일만 넣는다(`SEAM_VERSION` 3).
- 마스크 그리기(`ME`, 모드 `paint`): 학습 크기의 합성 전 + / − 그림(`side=rawpos|rawneg`, 배경은 + / − / 차이 ×4) 위에 마스크를 빨갛게 칠한다. 시작은 마스크 파일(`filemask`)이 있으면 그것, 없으면 부드럽게 하기 전 자동 마스크(`automask`, 쌍별 범위 → 전체 범위). 왼쪽 버튼 칠하기·오른쪽 버튼 지우기, B·E·[ ]·Ctrl+Z(되돌리기 30번), 커서 원은 실제 크기. 저장은 PNG data URL → `POST /api/slider_pair_mask` → `save_mask_file` 이 + 그림의 원래 크기 L 그림으로 `<앞 그림>_mask.png`(이미 있는 마스크 파일이면 그 파일)에 쓴다. `png: null` 은 삭제(화면에서 `askConfirm`, 되돌릴 수 없음). 저장하지 않고 다른 쌍으로 가면 `ME.drafts` 에 남고 타일에 "저장 안 됨"(새로고침 시 경고). 전체 마스크 합성이 꺼져 있거나 쌍이 "끔"이면 저장해도 쓰지 않는다고 알린다. 합성 그림 주소에 `&v=PP.ver` 를 붙여 설정·마스크를 바꾸면 새로 받는다. 오른쪽 미리보기(`#mePv`, `mePreview`)는 그리는 대로(0.12초 간격, 1장 약 40ms) 학습에 들어갈 합성 그림 또는 배울 차이 ×4 를 보여 준다. 마스크를 상자 흐림 3번으로 가우시안 근사(σ = max(2, 폭 × 1%), 서버 `pair_mask` 와 같은 폭)한 뒤 마스크 밖 기준(`meKeep`)과 합성한다. 저장 후 서버 합성과 비교: 평균 차 0.00, 최대 2/255. 편집기 위에는 사용자가 정한 원칙 문구를 경고색 상자(`.me-rule`)로 둔다: "빨간 곳이 마스크(두 그림의 차이를 배울 곳)이다. 목표외에는 최대한 빼면서 그림을 자연스럽게 만들어야한다. 그게 불가능하면 제외하라". "이 쌍 제외" 버튼은 경고색(`.btn.caution`, `--warn`)이다.
- 경계 점검: 마스크가 켜져 있으면 목록 위 "경계 점검"이 모든 쌍의 `/api/slider_pair_info?index=`(→ `{seam, area}`, 서버 `_pair_info_cache` 에 경로·크기·시각·설정·`SEAM_VERSION` 키로 기억)를 차례로 받아 배지 `N번 · 어긋남%`(3% 이상 노랑, 6% 이상 빨강, `SEAM_LEVELS`)를 달고 "어긋남 순"으로 정렬한다. `PP.info` 는 순번이 아니라 + 그림 경로가 키다(제외하면 순번이 당겨지므로). 오른쪽 "경계선" 보기는 + 합성 그림 위에 마스크 50% 테두리를 빨강으로 그린다(`drawPairSeam`).
- 마스크 합성 미리보기: `/api/slider_pairs` 가 저장된 설정의 `mask` 옵션을 함께 주고, 합성이 적용되는 쌍(`pairMasked`)은 `/api/slider_pair_image?index=&side=pos|neg|mask`(학습 해상도로 합성한 PNG, 서버에 최근 4쌍 기억)로 나란히·차이 강조·"마스크" 보기를 그린다. 확대 보기는 `data-zoomsrc` 를 쓴다. 저장된 설정 기준이라 저장 후 다시 읽힌다(`load()` 가 `PP.data` 비움).
- 결과 탭: 묶음에 `sample/<이름>_slider.json`(학습 파일이 샘플마다 씀)이 있으면 `sliderGridHtml` 이 스텝마다 프롬프트 × 배율 격자로 보여 준다(번호 = 프롬프트 × 배율 수 + 순번).
- 탭: 데이터셋(왼쪽 폴더 선택기 `#picker` 상시 표시, 오른쪽 `#dsRight`: `#dsStats` 점검(이미지·latent·TE 캐시 카드, 폴더별 `.subcard` 에 폴더 열기·삭제)·해상도·캡션·로더. 폴더 추가·교체는 왼쪽 선택기로만 하고, 삭제는 폴더가 둘 이상일 때만 나오며 `dataset.toml` 에서만 뺀다) / 자료 미리보기(왼쪽 폴더 그림 `#pvLeft`, 오른쪽 처리 결과 `#pvRight`) / 학습 설정(모델 + 학습 길이: 반복·에포크·배치·이미지·에포크당·총 스텝 카드) / 메모리·속도(+사용량 표·INT8 판단 카드) / 출력·샘플(+샘플 프롬프트 편집기·데이터셋 이미지) / 실행(전체 점검·이어서 학습 콤보·시작·추가 인자·명령) / 모니터(진행·그래프·로그) / 결과.
- 학습 길이 카드(`scheduleHtml`, `CFG_GROUPS` 의 `schedule`, 이미지·그림당 횟수·에포크당 스텝·총 스텝 카드 4칸 고정): 에포크는 학습 설정 파일 값, 반복은 폴더마다 있는 `[[datasets.subsets]]` 값, 배치는 dataset.toml 값이다. 입력칸 id(`s0_num_repeats`, `c_max_train_epochs`, `d_batch_size`)는 원래 형식이라 입력 처리·저장은 그대로고, `datasetHtml` 은 이 항목을 건너뛴다. 폴더가 둘 이상이면 반복 칸이 폴더마다 나온다. 저장 안 됨 점은 `TRAIN_TAB_DS_KEYS` 로 학습 설정 탭에 찍는다. 격자 열 수가 폭에 따라 바뀌므로 `.grid-stack` 으로 모델과 한 열로 묶어 늘 모델 바로 아래에 둔다.
- 그림당 횟수(`data-est="seen"`)는 반복 × 에포크이고 배치와 무관하다. 폴더마다 반복이 다르면 범위로 보여 주고 판단은 평균으로 한다. `seenVerdict()` 가 `SEEN_BANDS`(그림 수별 일반 범위)와 `MIN_TOTAL_STEPS`(1000)로 적은 편·적당·많은 편·스텝 적음을 고르고, 범위에 드는 에포크를 알려 준다. 이 기준은 일반적인 LoRA 경험칙이고 MOSS 로 잰 값이 아니므로 화면에도 그렇게 적는다.
- 총 스텝은 `stepsEstimate()` 하나로 계산한다. 이미지 수만 마지막 점검(`S.check`) 값이고 에포크·배치·반복은 입력 중인 값이라 저장 전에도 바뀐다. `[data-est]` 요소(학습 길이 줄·KPI·실행 탭)와 INT8 카드가 `updateStepEstimate()` 로 함께 갱신된다.
- 업스케일 안 함(`bucket_no_upscale`)은 데이터셋 탭 스위치고 기본값은 `dataset.toml` 의 `true` 다. 키가 없는 파일은 sd-scripts 기본값대로 꺼짐으로 보여 준다. `updateBucketRows()` 가 쓰이지 않는 버킷 항목을 흐리게(`.row.off`) 하지만 입력은 막지 않는다.
- 자료 미리보기(`V`): 왼쪽 목록은 저장된 폴더(`/api/dataset_images`)이고, 처리 결과는 화면의 버킷 값(`previewQuery`, 저장 전 값 포함)으로 만든다. 탭에 돌아올 때 값이 바뀌었으면 다시 계산한다. 작업 프로세스는 그림을 처음 고를 때 뜬다.
- 전체 화면 보기(`VW`, `#viewer`): 모든 칸이 처리 후 그림 기준 좌표(`cx`, `cy`, `zoom`)를 공유하고, 처리 전 칸은 `sx`·`sy`·`-crop` 으로 같은 위치에 맞춘다. 캔버스 백킹은 장치 픽셀(`devicePixelContentBoxSize`)이고 배율 100% 는 그림 1픽셀 = 장치 픽셀 1개다. 1배 이상은 최근접으로 그린다. 조작: WASD·드래그 이동, 휠 확대/축소(커서 고정, `ZOOM_STEPS`), 우클릭·Esc 닫기.
- 출력·샘플 탭은 스크롤 없이 한 화면이다(`#pane-output.on` 세로 flex, `#grid-output` 은 `.grid` 를 물려받으므로 `align-items: stretch` 필수). 위쪽 띠(`outputStripHtml`)에 파일 이름·형식·저장·샘플 주기 스위치를 두고, 입력칸 id 는 그대로 `c_<키>` 라 입력·저장 처리는 공통이다. 경로 3개는 `#outPaths` 에 접혀 있고 `updateOutSummary` 가 한 줄 요약(문제 있으면 빨강)을 보여 준다. 프롬프트 파일이 없으면 펼쳐서 시작한다. 도움말은 항상 펼치지 않고 `hintHtml`(물음표 + `title`)로 보여 준다.
- 프롬프트 카드는 입력칸을 모두 DOM 에 두고 `.pcard.active` 만 펼친다. 접힌 카드는 첫 줄과 크기·스텝·시드 요약만 보이고(`updatePromptMini`), 캡션 넣기·저장·복제·삭제 로직은 그대로다. 갤러리 스크롤은 `.gscroll` 이 맡는다(UI-006).
- 샘플 프롬프트: `prompts.txt` 를 `S.pitems` 로 파싱해 칸으로 편집하고 입력할 때마다 `serializePrompts()` 로 `S.prompts` 를 다시 만든다. 주석·빈 줄은 `{raw}`, 알 수 없는 옵션(`--am` 등)은 `extra` 로 보존한다. `.txt` 가 아닌 파일이나 "텍스트로 편집"은 원문 편집이다. `#gallery` 는 출력 탭을 처음 열 때 `/api/dataset_images`(저장된 폴더의 이미지·캡션 후보)를 읽고, 썸네일은 `/api/thumb`. 이미지를 누르면 활성 프롬프트(`S.pActive`) 긍정 칸을 캡션으로 교체한다.
- 결과 탭: 출력 폴더는 학습끼리 함께 쓰므로 `/api/outputs` 가 `output_groups()` 로 `output_name` 별로 묶어 준다(LoRA·샘플 파일 이름 규칙, 묶음당 샘플 300장). 지금 설정의 이름은 위에 펼치고, 나머지는 `#histList` 안의 접는 항목(`details[data-hist]`)이다. 접힌 항목은 펼칠 때 그린다. 접힘 상태는 `H` + `moss_ui_history`(브라우저)에 기억하고, 데이터가 같으면 `H.sig` 로 다시 그리지 않는다. 같은 이름으로 다시 학습하면 한 묶음으로 합쳐진다. 탭 배지는 지금 이름의 샘플 수다.
- 설정 항목은 `CFG_GROUPS[].tab` 으로 탭에 배정 → `KEY_TAB` 으로 탭별 "저장 안 됨" 점. 점검 항목은 서버 `analyze()` 의 `add(level, msg, tab)` 로 탭이 붙고, 탭 배지(오류 빨강·주의 노랑, 실행 탭은 전체 합계)와 각 탭 상단 목록으로 나뉜다.
- 모니터 탭은 스크롤 없이 한 화면에 들어온다: `.pane.monitor.on` 이 `#main` 높이를 채우는 세로 flex 이고, 그래프(`.chart-wrap`, `flex: 1`)가 남는 공간을 쓰며 로그(`.logbox`)는 `clamp(110px, 18vh, 190px)` 다. 그래프 크기가 바뀌므로 다시 그리기는 `ResizeObserver` 로 한다. 1280×720·1400×900·1920×1080 에서 시험했다.
- 진행 막대(`#pBar`, 상단 `#topbarFill`)는 항상 초록이고 `renderEpochBar()` 가 에포크로 나눈다. 에포크 수는 로그 값(`st.epoch`), 없으면 설정 값이고 지금 칸은 `스텝 ÷ 총 스텝` 으로 정한다. 번호는 30개 이내로 건너뛰고 100에포크를 넘으면 구분선을 뺀다. loss 그래프에도 에포크 번호를 적는다.
- 게이지 색은 `METER_LEVELS`: 95% 이상 빨강, 85% 주황, 60% 노랑, 그 아래 초록. 학습 중 GPU 는 원래 99% 근처라 빨강이 곧 문제는 아니다.
- 탭 전환 셀렉터는 `#tabs .tab` 로 한정(폴더 선택기 안의 `.tab` 과 섞이지 않게).
- `toast(msg, err, anchor)`: `anchor` 를 주면 그 버튼 바로 아래에 띄운다(버튼이 화면 오른쪽이면 오른쪽 끝, 왼쪽이면 왼쪽 끝 맞춤). 중지 흐름의 알림이 `#btnStop` 을 쓴다. 다른 알림은 화면 아래 가운데다.
- 설정 항목 정의 옵션: `h` 도움말, `d` 기본값 표시, `short: true` 좁은 입력칸, `spin: { min, max }` 숫자 조절 위젯, `t: "pct"` 화면은 %·파일은 비율(1 이상은 절대 스텝으로 보고 비움, `full: true` 면 100% 까지), `t: "bool"` + `on`·`off` 는 문자열 설정을 스위치로 다룸(키가 없으면 켜짐, 다른 값은 꺼짐으로 보이고 건드리기 전까지 파일 값 유지), 카드는 `help`. 도움말은 sd-scripts 코드로 동작을 확인한 뒤 쓴다.
- **숫자 조절 위젯 규칙:** 사용자가 숫자 조절 위젯을 요청하면 항상 `spin` 형식을 쓴다 — 입력칸 안 오른쪽의 위/아래 화살표(누르고 있으면 반복) + 위젯 위 마우스휠 + 위아래 방향키. −/+ 버튼은 쓰지 않는다. 휠은 화면 스크롤 직후 200ms 동안 값을 바꾸지 않는다(스크롤하다 커서가 지나갈 때 설정이 바뀌지 않게).
- 학습률은 `spin.log` 로 맨 앞자리를 바꾸고(1→2→…→9→10), 로그 슬라이더(`LR_SLIDER`, 1e-6~1e-3)는 0.00001·0.0001 근처 ±0.08 자릿수에서 달라붙는다.
- 옵티마이저: 선택지에 `Muon`(torch 2.9 `torch.optim.Muon`)이 있고, 학습 탭에 `OPT_PRESETS`(AdamW / Muon) 버튼이 있다. 선택을 바꾸면 `syncOptimizerArgs` 가 `OPT_DEFAULT_ARGS` 로 인자 칸을 채우거나 비운다. 인자 칸이 비었거나 이전 옵티마이저 기본값일 때만 바꾸고, 직접 고친 인자는 그대로 두고 알린다. Muon 인자는 `adjust_lr_fn='match_rms_adamw'`, `weight_decay=0.01` 이다(학습률은 AdamW 눈금). AdamW 인자는 `weight_decay=0.01`, `betas=(0.9,0.99)` 로, 사용자가 kohya 에서 쓰던 값이다(기존 LoRA 메타데이터 `ss_optimizer` 로 확인). 인자를 비우면 torch 기본값 `betas=(0.9, 0.999)` 라 다르다. 불러온 설정은 자동으로 바꾸지 않으므로 인자가 빈 옛 프로필은 AdamW 프리셋 버튼을 눌러야 채워진다. sd-scripts `get_optimizer` 로 만들어 LoRA 모양 텐서로 3스텝 도는 것을 확인했고, 실제 학습도 끝까지 돌았다(2026-11-05, rank 64/alpha 32, lr 2e-4, cosine, 배치 4, DiT INT8·FA2, 9600스텝, 오류·NaN 없이 종료, 2.95 s/step, avr_loss 0.28). 품질 비교는 하지 않았다. LoRA 파라미터는 `lora_down`·`lora_up` 2차원뿐이라 Muon 이 2차원만 받는 제약에 걸리지 않는다.
- 학습 탭의 Rank/Alpha 프리셋은 `RANK_PRESETS`. 기본값 32/16·AdamW·cosine 은 `moss_lora_32gb.toml` 에 있다. 입력칸 `d` 는 비웠을 때 sd-scripts 가 쓰는 값이라 바꾸지 않는다.

### moss_ui.py 구조
- 주석 보존 TOML 편집: `split_tables` → `toml_set`(키 교체 / `None`이면 주석 처리 / 주석된 키 되살림 / 없으면 섹션 끝 추가) → `tomllib` + `toml` 둘 다로 검증 후 원자 저장.
- 숫자는 `{"raw": "1e-4"}` 로 받아 사용자가 쓴 표기를 그대로 쓴다.
- `analyze()`: 경로·옵션 조합·데이터셋(캡션 누락/빈 캡션/구분자 오류/저해상도/캐시 수) 점검. 오류가 있으면 `/api/start` 가 409 (UI 에서 두 번 누르면 강제 시작).
- 학습 시작: `start()`(화면)가 먼저 `save()` 로 저장하고, 저장에 실패하면(숫자 형식 오류 등) 예전 값으로 돌지 않도록 시작하지 않는다. 그 뒤 `TrainRunner.start` 가 설정 사본을 만든다. 사본 실패는 로그에 남기고 학습은 계속한다.
- 설정 저장·불러오기: "다른 이름으로 저장"은 `/api/save_profile` — 원본 세 파일을 복사해 경로를 사본으로 바꾸고 `output_name` 을 이름으로 맞춘 뒤(같은 이름이면 결과 LoRA 를 덮어씀) 저장 안 된 변경을 `save_all` 로 적용한다. 원본은 바뀌지 않고, 같은 이름은 거부한다. 불러오기는 헤더 드롭다운. 마지막 설정은 `moss_ui_config`(브라우저)에 기억한다. 설정 경로 검사는 전부 `is_config_path` 로 한다.
- triton: `triton_info()` 를 `/api/load` 가 주고 `triton` 옵션이 있는 항목(DiT INT8·TE INT8·compile)에 `tritonBadge` 로 표시한다. `analyze()` 도 같은 값을 쓴다.
- Flash Attention 2: 메모리·속도 탭 스위치(`attn_mode`, 켬 `flash`·끔 `torch`), 기본은 켜짐이다. 키가 없는 설정도 `moss_train.py` 가 `flash` 로 실행한다. `train_moss.bat` 은 파일 값을 그대로 쓰므로 키가 없는 옛 프로필은 `torch` 다. `flash_info()` 로 설치 배지를 보여 주고, `analyze()` 는 미설치·bf16/fp16 외 정밀도를 오류로 막는다. 패키지는 venv 에 `flash_attn-2.8.3+cu128torch2.9`(mjun0812 v0.7.13, SHA-256 `2c5a1835…`)를 `--no-deps` 로 설치했다. 실측(2026-11-01, 1152×864·배치 4·rank 64·DiT INT8, 60스텝, 샘플 포함, 오류 없음): 4.5~4.7 s/step. 이전 기록 6.6~7.1 s/step 대비 약 1.5배이고, 소형 측정의 추정치(약 3 s/step)에는 못 미친다. 같은 시점 torch 대조군은 없다.
- 스텝당 시간: `TrainRunner._step_time` — 최근 30스텝의 tqdm 경과 시간 간격 평균, 가장 큰 간격 하나(샘플 생성·저장)는 뺀다. 벽시계가 아니라 로그 값이라 UI 를 다시 켜도 같다. 이미지당 시간은 로그의 `batch size per device` 로 계산한다.
- 시스템 게이지: `SystemMonitor` 가 `nvidia-smi` 와 `GlobalMemoryStatusEx` 를 2초 간격으로 읽어 `/api/status` 의 `system` 에 싣는다. 화면이 10초 넘게 요청하지 않으면 읽지 않는다. 메모리 90% 이상이면 게이지 아래에 경고 문구가 나온다.
- 남은 시간은 tqdm 값이 아니라 `(총 스텝 - 현재 스텝) × 최근 스텝당 시간`이다. 샘플 생성·저장 시간은 포함하지 않는다. 모니터의 강조 칸과 헤더 상태 표시에 함께 나온다.
- `TrainRunner`: 학습 출력을 **파이프가 아닌 파일**로 직접 쓰게 하고 그 파일을 tail 한다 → UI 를 꺼도 학습이 죽지 않고, 다시 켜면 pid+생성 시각으로 확인해 다시 붙는다.
- 중지: `stop()` 이 `.moss_stop_request` 를 만들면 `moss_train.py` 가 그 스텝이 끝난 뒤 상태 폴더를 저장하고 정상 종료한다(`moss_stopped <폴더>`). 스텝 시작 전이거나 두 번째 누름(`강제 중지`), `STOP_TIMEOUT` 초과면 `taskkill /T /F` 로 저장 없이 끝낸다.
- 이어하기: `resume_states()` 가 출력 폴더의 `*-state` 를 최신순으로 주고, 콤보에서 고르면 `--resume <폴더> --skip_until_initial_step` 로 시작한다. 고른 지점은 한 번만 쓴다.
- 이어하기 정리: `TrainRunner.resume_path`(상태 파일 `resume` 키에도 저장해 UI 를 다시 켜도 유지)로 이어 시작한 폴더를 기억하고, 끝까지 가면(종료 코드 0, 다시 붙은 학습은 진행률 스텝 = 총 스텝, 중지 요청·`moss_stopped` 없음) `remove_resumed_states` 가 그 폴더와 같은 이름의 더 오래된 중지 상태(`-stepNNNNNNNN-state`)를 지운다. 에포크마다 저장한 상태(`-000001-state`)는 남긴다. 지운 목록은 `/api/status` 의 `cleaned` 와 로그 `[UI] 이어하기를 마쳐…` 줄로 나온다. UI 서버를 고친 뒤 다시 켜야 적용된다(이미 실행 중인 서버는 옛 코드).
- 중단 지점 삭제: 콤보 옆 `#btnDelState` → `askConfirm` → `/api/delete_state`. 서버는 `resume_states` 목록에 있는 폴더만, `delete_state_dir`(train_state.json 이 있는 `*-state` 만)로 `shutil.rmtree` 한다(휴지통 아님). 지금 그 지점에서 이어 학습 중이면 409.
- 같은 이름 경고: `/api/start` 가 설정 오류 검사 다음에 `existing_outputs()`(같은 `output_name` 의 LoRA·샘플·상태 폴더 수)를 보고 409 `conflict` 를 준다. 화면은 `askConfirm` 창(확인=`overwrite: true` 로 다시 요청, 취소·Esc·바깥 클릭=시작 안 함)을 띄운다. 이어하기는 묻지 않는다. `askConfirm(title, msg, okLabel)` 은 페이지 안 `#dlg` 창이고 Promise 를 돌려준다(첫 포커스는 취소). 예전의 "8초 안에 두 번 누르기" `confirmBox` 는 설정 오류 강제 시작에만 남아 있다. `moss_resume step= total=` 줄을 읽어 진행률에 더한다(tqdm 은 0 부터 셈). Rank·Alpha·배치가 저장 당시와 다르면 콤보 아래에 경고한다.
- 학습 폴더 선택 창: `/api/training_sets`(기준 폴더 아래 `training` 폴더를 찾아 이미지 폴더 목록, 60초 캐시), `/api/dir`(한 단계 탐색). 기준 폴더 기본 `D:/AI/training/source`(브라우저에 기억). 구조는 `<주제>/.../training/<세트>/<반복_이름>` — 폴더 이름 앞 숫자가 `num_repeats`, "세트 전체 사용"은 `N_` 형식 폴더만(ORIGINAL_FORMAT·DISCARDED 제외). 적용하면 바로 저장.
- 폴더 판정: `/api/dir?detail=1` 이 `verdict`(`folder_verdict`: ok/warn/bad/skip/none)와 `subfolders`(`subfolder_report`: 깊이 3·폴더 300개까지, `usable`=`N_` 형식이고 제외 폴더 아님)를 준다. 선택한 폴더만 `scan_subset` 으로 캡션 내용까지 읽고, 하위 폴더는 `dir_stats` 로 이름 짝·빈 파일만 본다. `dir_stats.captions` 는 파일 수가 아니라 내용 있는 캡션과 짝이 맞는 이미지 수.
- 하위 폴더 일괄 등록은 폴더마다 `[[datasets.subsets]]` 한 칸씩 만든다(폴더별 반복 수 유지, DISCARDED 등 자동 제외). 20개 초과나 탐색 잘림이면 버튼을 숨긴다.
- 미리보기 처리: `PreviewWorker` 가 `moss_preview.py` 와 JSON 줄로 통신한다. 리사이즈는 학습 코드(`BucketManager`, `trim_and_resize_if_required`), VAE 는 학습 캐시 latent 복원이고 캐시가 없으면 같은 방식으로 인코딩 후 복원한다. 낮은 우선순위·CPU 전용이라 학습 중에도 쓸 수 있고, 10분 안 쓰면 끝나며 UI 를 끄면 입력이 닫혀 끝난다. `resize_interpolation`·VAE 경로는 화면에 없어 저장된 설정에서 읽는다(`preview_options`). 학습에서 실패할 버킷 값은 sd-scripts 의 assert 메시지가 그대로 화면에 나온다(422).
- 보안: Host/Origin 검사, POST 는 JSON 만, 설정 파일은 my_moss 의 `.toml` 만, 이미지는 출력·데이터셋 폴더 안 이미지 확장자만 제공.

## 주의사항
- 학습 로그의 진행률은 tqdm `steps: NN%|...| a/b [경과<남은, 속도, avr_loss=x]` 를 `\r` 단위로 파싱한다. 정규식이 `timesteps:` 같은 다른 진행바에 걸리지 않게 앞 글자 lookbehind 필수.
- 터미널 없이 실행하면 rich 로그가 80칸에서 줄바꿈된다 → 자식 환경에 `COLUMNS=160`.
- `--show_timesteps console` 은 모델을 로드하지 않고 1분 안에 끝나므로 UI 실행기 테스트용으로 좋다 (GPU 사용 중이어도 안전).
- `loss/epoch_average` 의 x 값은 스텝이 아니라 에포크 번호 → 그래프에서는 wall_time 으로 스텝 위치를 찾는다.
- 샘플 프롬프트 줄은 `library/sampling.py` 가 `" --"` 로 나눈다. 캡션의 ` -- ` 뒤가 사라지거나 옵션으로 읽히므로 `promptSafe` 가 ` —` 로 바꾸고, 줄바꿈은 문자 `\n` 으로 적는다. 맨 앞 `#` 은 주석으로 처리되어 지우고, 긍정이 빈 칸은 파일에 쓰지 않는다. 고칠 때는 `load_prompts` 로 왕복을 확인한다.
- `caption_dropout_rate` 는 UI 에서 `[general]` 공통값이다. 폴더나 `[[datasets]]` 에 값이 있으면 그쪽이 우선하므로 `analyze()` 가 경고한다. TE 디스크 캐시에는 만들 때의 값이 저장되고 `is_disk_cached_outputs_expected` 는 키가 있는지만 봐서, 값을 바꿔도 캐시를 지우기 전에는 학습에 반영되지 않는다(오류 없음). `cached_dropout_rate()` 가 폴더마다 캐시 하나를 읽어 설정과 다르면 경고한다.
- `lr_warmup_steps` 는 toml 에서 실수(0.05)면 총 스텝 대비 비율, 정수면 절대 스텝이다. UI 는 비율만 % 로 보여 주고, 절대 스텝은 칸을 비운 채 자리표시자로 알린다(저장 전까지 파일 값 유지).
- `constant` 스케줄러에 워밍업을 주면 `does not require num_warmup_steps` 로 학습이 시작되지 않는다. `analyze()` 가 오류로 표시한다.
- LoRA 출력 배율은 alpha ÷ rank 이다. 문서의 학습률 1e-4 는 16/1(0.0625) 기준이라 32/16(0.5)은 배율이 8배다. `analyze()` 는 alpha 값이 아니라 `alpha ÷ rank × 학습률` 이 4e-4 이상일 때만 알린다(예전 문구는 alpha > 1 이면 늘 떠서 잘못된 조언이었다). anima_lora 의 MOSS 기본값 32/128(배율 4)은 alpha 만 따로 시험해 고른 값이 아니다: `docs/moss/channel_scaling.md` 의 "Default history" 에 따르면 16/16 lr 1e-4 에서 alpha 를 올려 본 뒤 32/128 lr 2e-5 로 옮겼고, 이후 alpha 는 그대로 두고 lr·옵티마이저·초기화를 바꿨다. 근거는 30장 1세트 눈 비교다. AdamW 에서 배율을 올리면 `up` 의 유효 학습률이 같은 배수로 오른다.
- `computer` 도구의 scroll 은 페이지에 `wheel` 이벤트를 보내지 않는다. 휠 동작은 Playwright `page.mouse.wheel`(시스템 python 에 설치됨)로 시험한다.
- sd-scripts 데이터셋 설정에는 `recursive` 키가 없다. `[[datasets.subsets]]` 에 넣으면 `extra keys not allowed` 로 학습이 시작되지 않고, 이미지는 `image_dir` 바로 아래만 읽는다(`glob_images(subset.image_dir, "*")`). `analyze()` 가 이 키를 오류로 표시한다.
- `bucket_no_upscale = true` 면 최소·최대 버킷은 버킷 선택에 쓰이지 않지만, `min ≤ resolution ≤ max` 검사는 그대로라 값이 틀리면 학습이 시작되지 않는다. 시작할 때 `min_bucket_reso and max_bucket_reso are ignored` 경고가 나오는 것은 정상이다. 넓이가 `resolution²` 을 넘는 이미지는 여전히 축소된다.
- 총 스텝 예상(`stepsEstimate`)은 `이미지 ÷ 배치` 라 버킷이 많으면 실제보다 적다. 스텝은 버킷별로 올림해서 더한다(fable 반복 6: 배치 2 는 294 로 같고, 배치 4 는 예상 147·실제 154).
- `--resume --skip_until_initial_step` 로 이어가면 sd-scripts 의 `global_step` 은 전체가 아니라 지금 에포크 안의 스텝부터 다시 세고, tqdm 총계·`train_state.json`·TensorBoard x 값도 그 기준이다. 재개 뒤 저장한 상태는 위치가 틀어지므로 `moss_train.py` 가 `accelerator.save_state` 를 감싸 실제 스텝을 다시 적는다. 끝나는 조건은 에포크 수라서 총 스텝은 맞다. 이어한 구간은 TensorBoard 에서 새 실행으로 나오고 x 축이 에포크 안 번호다.
- 이어하기 실측(2026-10-31, 256, 120스텝, 57·96 에서 중지): 중지 요청 후 3초 안에 저장·종료, 세 구간의 학습률이 코사인 곡선과 1e-12 이내로 일치, 최종 스텝 120/120. 상태 폴더는 rank 32 기준 약 0.85GB(LoRA 284MB + 옵티마이저).
- 이어하면서 배치를 바꾸면 시작은 되지만 위치는 스텝 수 기준이다. 총 스텝만 새 배치로 다시 계산하고 저장 스텝은 그대로 쓰므로 학습률 위치와 총 이미지 수가 달라진다. 실제 스케줄러로 계산(이미지 36,500): 4→2 를 5000스텝에서 바꾸면 진행 54.8%→27.4%, lr 4.25e-5→8.26e-5, 이미지 +27.4%. 2→4 를 4000스텝에서 바꾸면 21.9%→43.8%, 이미지 -21.9%. 저장 스텝 ≥ 새 총 스텝이면 `max_train_steps should be greater than initial step` 로 시작 실패. 초반(400스텝, 4→2)은 차이가 +2.2% 뿐이다. 실제 학습으로는 시험하지 않았다.
- 학습 중 샘플 프롬프트 파일을 고치면 샘플마다 파일을 다시 읽어 `--w --h --s --l --fs --d` 와 줄 구성은 바로 반영된다. 글은 학습 시작 때 만든 TE 캐시(`sample_prompts_te_outputs`)에 있는 문장만 쓸 수 있고 TE 캐시를 쓰면 인코더가 없다: 새 긍정문은 `Cannot encode prompt, skipping sample` 로 그 샘플을 건너뛰고, 새 부정문은 CFG 없이 생성한다. 학습은 죽지 않는다. 중지→이어하기를 하면 시작 때 다시 인코딩하므로 반영된다.
- `--compile` 기본값(`dynamic=None`)은 이 환경에서 쓸 수 없다(GPU-005, torch 2.9.1). 텍스트 길이 L 이 배치 최대값이라(캐시는 패딩 없음) 버킷이 1개여도 블록 입력 `[B, N+L, D]` 이 바뀌고, 첫 길이 변경에서 동적 컴파일로 넘어가 역전파 컴파일 중 `tiling_utils` → `is_constant()` → `torch/utils/_sympy/functions.py` `assert p >= 0` 로 죽는다. 실제 `MossImageBlock`+LoRA 소형 재현(dim 512, 3블록): INT8+체크포인팅 2/2 실패, INT8 만 실패, 둘 다 없음 실패, 체크포인팅만 통과(sympy 임의 대입이라 1회 통과는 안전하다는 뜻이 아님). `--compile_dynamic false --compile_cache_size_limit 64` 는 통과하지만 새 길이마다 약 20초(소형 기준, INT8 튜닝 약 9초 포함) 컴파일하고 grad_mode 가 달라 샘플용 컴파일이 따로 든다. twinxx 는 1에포크에 배치 최대 길이 43종이라 기본 한도 8·권장 32 로는 모자란다. 실제 크기로는 시험하지 않았다.
- ComfyUI 추론의 `Error running sage attention: Input tensors must be in dtype` 는 실패가 아니다(COMFY-009). 워크플로의 `MOSSStreamFP32` 가 텍스트 2블록을 fp32 로 돌려 그 두 블록만 PyTorch attention 을 쓴다(이미지당 스텝 × 2 × 2 줄). 로그는 `custom_nodes/ComfyUI-SageFp32LogFilter` 가 실행당 1줄로 줄인다.
- sd-scripts 의 ConvRot INT8 은 `comfy_kitchen` 이 아니라 `library/convrot_int8_kernels.py` 포트라서 anima_lora 의 수정이 들어오지 않고, comfy-kitchen#289 와 같은 bf16 반올림이 있다(GPU-006, 회전도 bf16). `layers.20.proj.o` + 합성 활성값 시험에서 fp32 입력이 오차 -4.0%, 시간 차이는 편차 수준이다. 단 anima_lora 문서는 bf16 스트림에서 fp32 입력이 블록 7~27 기울기 p90 을 높였다고 적으므로 커널만 고치지 않는다.
- `sorryhyun/MOSS-Image-Base-int8`(`moss_image_base_int8_gptq.safetensors`, 5.04GiB, GPTQ, Apache-2.0)는 sd-scripts 와 형식이 맞는다(2026-11-02, 원격 헤더와 레이어 2개만 받아 확인). 키 463개가 로컬 bf16 파일(qkv 분리 후)과 같고, int8 252개가 `DIT_CONVROT_INT8_TARGET_KEYS` 대상과 같으며, 레이어마다 `.comfy_quant`(int8_tensorwise·convrot·256)가 있어 `has_comfy_quant_tensors` 로 자동 인식된다. sd-scripts 의 `dequantize_int8_convrot_weight` 로 복원한 오차는 1.06~1.24%(같은 레이어 RTN 0.86~0.98%)다. 회전 없이 읽으면 137% 이므로 회전 방식도 같다. 이 파일을 쓰면 UI 의 DiT INT8 스위치를 꺼도 int8 로 돈다. 역전파도 GPTQ 가중치를 복원해 쓴다(anima_lora 는 역전파에 bf16 의 RTN 사본을 쓴다). 로드 시 LoRA 병합은 오류로 막힌다. 실제 학습으로는 시험하지 않았다. 같은 사람이 올린 `anima-base-v1.0-int8` 은 Anima(Cosmos) 모델용이라 MOSS 와 관계없다.
- anima_lora v2.4.0 비교(2026-11-01): 5070 Ti 1.05~1.10 s/이미지가 이 PC 의 5090 sd-scripts 1.64~1.77 s/이미지보다 빠르다. 조건이 다르다: sd-scripts 는 체크포인팅·compile 없음·`attn_mode=torch`·역전파 bf16·torch 2.9.1·rank 64·배치 4·AdamW, anima_lora 는 budget 0.3·compile·FA2·양방향 int8·torch 2.14.1·rank 32·배치 1·Muon. 5090 에서 anima_lora 는 재지 않았다.
- 스텝 시간은 대부분 SDPA 다(2026-11-01 소형 측정, RTX 5090, B=4, L=4160, 24헤드). 이 venv(torch 2.9.1)의 SDPA 는 블록당 순전파 약 24ms·순전파+역전파 약 138ms(마스크 무관), 42블록·체크포인팅이면 약 6.8초다. 선형층은 실제 가중치 기준 약 1.6초(순전파 9.2ms ×2 + 역전파 bf16 19.5ms). 합이 실제 6.6~7.1 s/step 보다 큰 것은 합성 입력 소형 측정이라서다. FA2 는 anima_lora venv(torch 2.14.1)에서 순전파 6.5~11ms·순전파+역전파 19~29ms 라 스텝 약 3초로 추정하지만 실제 학습으로는 재지 않았다. 이 venv 에는 `flash_attn` 이 없고 맞는 wheel 은 mjun0812 v0.7.13 `flash_attn-2.8.3+cu128torch2.9-cp311-cp311-win_amd64.whl`(239MB) 이다. 패딩이 있으면 코드는 `flash_attn_varlen_func` 를 탄다.
- 역전파 선형층(블록당): bf16 19.5ms, `--convrot_int8_bwd int8` 12.5ms, anima_lora 의 `wq_t` 방식 9.2ms. `Muon` 은 sd-scripts `get_optimizer` 로 만들어진다: `optimizer_type = "Muon"`, `optimizer_args = ["adjust_lr_fn='match_rms_adamw'", "weight_decay=0.01"]`(값은 `ast.literal_eval` 이라 따옴표 필수). 실제 학습으로는 시험하지 않았다.
- 품질 영향 측정(2026-11-01, 실제 twinxx 2장·실제 가중치·σ=0.5·48×48 토큰·텍스트 48/67, CPU 에서 뽑은 q/k/v·기울기). FA2 는 anima_lora venv(torch 2.14.1) 값이다.
  - FA2 와 SDPA: 유효 토큰의 fp32 대비 오차가 둘 다 0.09~0.18%로 같고 서로의 차이는 0.05~0.13%, 기울기 차이는 `dq`·`dk` 0.2~1.1%, `dv` 0.03% 이하다. 패딩 경로(`flash_attn_varlen_func`)와 길이 0 구간(배치에서 가장 긴 샘플)도 유한값이고 결과가 같다. 패딩 칸 출력은 SDPA 와 다르지만(패딩끼리 어텐션) 실제 기울기가 정확히 0 이고 다음 블록에서 키로 가려져 학습에 닿지 않는다. 비교할 때 패딩 칸에 임의 기울기를 넣으면 `dv` 62% 같은 가짜 차이가 나온다.
  - 역전파 선형층 `dY @ W` 의 fp32 대비 오차(24층 평균): 양자화 없는 bf16 0.24%, 지금(bf16 복원) 0.96%, `wq_t` 1.49%(최대 2.98%), `--convrot_int8_bwd int8` 3.29%(최대 9.53%). 이 플래그는 품질 때문에 쓰지 않는다.
  - Muon: `lora_up` 0 초기화로 첫 스텝 `lora_down` 기울기가 0 이어도 `eps` 덕에 유한값이고, 504개 파라미터 step 은 rank 32·64 모두 약 0.1초다. lr 1e-4·cosine·배치 4·rank 64/alpha 32 조합은 anima_lora 도 시험하지 않았다.
  - EMA 는 anima_lora 의 상수 lr 짝이다. cosine 이면 마지막 10% 구간의 평균 lr 이 최고값의 약 0.8%라 EMA 가 원본과 거의 같아진다(계산값).
- 학습 중 GPU 소형 시험도 학습을 늦춘다(메모리 2%·낮은 우선순위로도 6.8→8.5 s/step). GPU 를 쓰는 시험은 학습 중에 오래 돌리지 않는다.
- GPU 메모리 진단: `nvidia-smi` 의 앱별 값은 Windows 에서 `[N/A]` 다. `Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory` 의 `DedicatedUsage`/`SharedUsage` 로 프로세스별 값을 본다(`Get-Counter` 는 한국어 Windows 에서 이름이 달라 불편). 게이지의 VRAM 은 PC 전체 값이라 Ollama(`llama-server`) 등이 포함된다. 형식화 카운터(`Formatted`)의 속도 값은 첫 읽기가 0 이므로 `PerfRawData` 를 두 번 읽어 나눈다.
- 실제 학습 측정(2026-10-31, twinxx 1825장 × 반복 2, 1152×864 버킷 1개, rank 64, DiT INT8, 배치 4): 100스텝 이후 6.6~7.1 s/step = 이미지당 1.64~1.77초(INT8 배치 2 의 1.75초와 같음). 총 36,500장이라 약 17시간. 학습 프로세스 VRAM 전용 19.0GB·공유 72MB, 페이징 약 0.8MB/s. 총량이 원인이고 배치·공유 메모리는 원인이 아니다.
- UI 시험 서버(7866)도 실제 `ui_logs/` 와 `.moss_ui_state.json` 에 쓴다. 7866 에서 학습을 시작하는 시험은 끝나고 둘 다 복원한다.
- 미리보기 실측(2026-10-31, CPU 8스레드, 약 1MP): 작업 프로세스 시작 약 7초, VAE 캐시 복원 약 11초, 인코딩+복원 약 15~17초. 처리 결과를 다시 인코딩한 latent 는 학습 캐시와 평균 절대 차 0.00066(표준편차 1.53), 캐시 복원과 새 인코딩의 차는 최대 1/255 → 미리보기가 학습 입력과 같다.
- 전체 화면의 Esc 는 브라우저가 먼저 처리해 keydown 이 안 올 수 있으므로 `fullscreenchange` 로도 닫는다. WASD 는 한글 입력 상태에서 `e.key` 가 달라지므로 `e.code` 로 읽는다. CSP 가 `blob:` 이미지를 막으므로 큰 그림은 `fetch` → `createImageBitmap` → 캔버스로 그린다.
- Playwright `device_scale_factor` 는 `devicePixelContentBoxSize` 에 반영되지 않는다. 고DPI 시험은 `--force-device-scale-factor=1.5` + `no_viewport=True` 로 한다. CSP 를 켠 채 시험하려면 `wait_for_function` 대신 `page.evaluate` 로 기다린다.
- `--show_timesteps` 는 데이터셋을 만들기 전에 끝난다. 버킷을 확인하려면 `config_util.generate_dataset_group_by_blueprint` 를 직접 호출한다(모델 불필요).

## 슬라이더 LoRA (`moss_slider.py`, 2026-11-07)
- **그림 쌍 방식**(`slider_method = "pair"`, 기본): `moss_train.py` 가 학습 전에 `prepare_pair_args` 로 쌍 폴더(`slider_pair_dir`) 하나의 그림을 이름순(숫자는 크기순, 대소문자 무시)으로 늘어놓고 앞에서부터 2장씩 묶고(1,2,3,4 → (1,2)(3,4), `slider_pair_first` 기본 neg(2026-11-09 부터)면 앞이 −·뒤가 + = 원본 → 바뀐 그림 순, pos 면 앞이 +, 홀수면 마지막 1장 버림 — 중간에 빠지면 뒤가 모두 어긋나므로 `analyze()` 가 경고, 묶음 그림 이름은 `0001_<앞 그림 이름>`), 장수가 다르면 뒤쪽은 버림 — 중간에 빠지면 뒤가 모두 어긋나므로 `analyze()` 가 경고), 쌍마다 + 크기 기준으로 두 그림을 같은 크기(면적 ≤ 해상도², 간격 배수로 내림, 늘리지 않음)로 맞춰 [+ | −] 묶음을 만든다. 데이터셋 설정은 사용자 dataset.toml 의 `[general]`·첫 `[[datasets]]` 를 이어받고 `bucket_no_upscale`, 면적 한도 ≥ 가장 큰 묶음, `flip_aug`·`random_crop` 끔으로 고친다. 이러면 sd-scripts 의 `select_bucket` 이 묶음 크기를 그대로 버킷으로 써서 자르거나 늘리지 않는다(해상도 512·1024, 간격 32·64 에서 `BucketManager` 로 확인). 뒤집기를 켜면 +·− 가 서로 바뀌므로 반드시 끈다.
- 그림 쌍 학습: 묶음을 반으로 나눠 따로 VAE 인코딩(`encode_images_to_latents`. VAE 인코더 어텐션이 두 그림을 섞지 않게)하므로 latent 캐시는 강제로 끈다. 같은 노이즈·σ 로 `(1−σ)·x + σ·ε` 를 두 쪽에 만들고, 같은 캡션으로 + 는 배율 +1, − 는 배율 −1 로 학습한다. TE 캐시는 그대로 쓴다.
- 그림 쌍 목표(`slider_pair_loss`, 2026-11-08):
  - `diff`(기본, ADDifT 와 같은 생각): 원본(배율 0) 예측 f0 을 기울기 없이 두 번 구하고 `D = f0(x−ₜ) − f0(x+ₜ) + (x− − x+)` 로 둔다. 목표(+1) = `f0(x+ₜ) + s·D`, 목표(−1) = `f0(x−ₜ) − s·D` 다(`s = slider_pair_scale`, 기본 0.5 = −2~2 슬라이더, 배율 2 에서 쌍의 차이 하나). 깨끗한 그림 추정이 원본보다 `s·(x̂− − x̂+ + x+ − x−)` 만큼 옮겨 간다. 노이즈가 많으면 쌍의 차이 그대로이고, 적으면 원본이 이미 알아 0 에 가깝다. 원본이 두 그림에서 함께 틀리는 부분은 빠진다.
  - `recon`(예전): 목표 `ε − x±`.
  - TrainTrain 의 ADDifT 코드(`train_diff2`)는 LoRA(±0.25)를 켠 대상 그림 예측을 원본 그림의 원본 예측에 맞춘다. ε 예측이면 위와 같지만, 흐름(v) 예측에 그대로 쓰면 차이가 `(1−σ)` 배로 줄어 노이즈가 많을수록 사라진다. 그래서 `(x− − x+)` 항을 더했다.
- 차이 학습 비교(2026-11-08, 합성 쌍 4개: 넓은/좁은 막대 다리 그림, 512, 120스텝, rank 16/8, AdamW 2e-4, σ 0.6~1.0, 어텐션만):
  - 속도는 diff 1.44 s/step, recon 1.20 s/step 이다.
  - 관계없는 프롬프트(고양이)에서 배율 0 대비 평균 픽셀 차이는 diff −1/+1 이 12.9/9.3, recon 이 14.0/12.6 으로 diff 가 15~26% 적다.
  - 그림 프롬프트에서는 두 방식 모두 −1 이 학습 그림 같은 픽토그램으로 바뀌었다. 차이 학습만으로 과적합이 없어지지는 않는다.
  - 합성 그림이 모델 분포와 멀어 극단적인 시험이다. 실제 자료로는 아직 비교하지 않았다.
- 학습할 층(`slider_layers`, 기본 `attn`): `moss_slider.apply_layer_args` 가 `network_args` 의 `exclude_patterns` 에 `.*\.ffn_.*`(모듈 원래 이름 전체 일치)를 더한다(이미 있으면 합침). 슬라이더 프리셋 중 화풍·질감·프롬프트 방식은 `all` 이다.
- 뒤 블록 제외(`slider_skip_last_blocks`, 기본 0, 자세·체형 프리셋 8): 같은 `apply_layer_args` 가 `layers\.(34|…|41)\..*` 를 더한다(`MOSS_BLOCKS = 42` 고정). 8 이면 LoRA 모듈 136개(블록 0~33 × q·k·v·o)다(6스텝 학습으로 확인).
- 그림 쌍 2차 결과(2026-11-08, 8쌍, 320스텝, rank 16/8, AdamW 2e-4 cosine, diff, s 0.5, 어텐션만, σ 0.6~1.0):
  - 그림체 영향은 크게 줄었고, +2 에서 간격이 조금 생겼다. −2 는 거의 변화가 없었다(원본이 이미 다리가 붙은 상태라 더 갈 곳이 없음).
  - 총 ‖ΔW‖ 는 2.88 로 참고 Thighs 7.74·Hips 6.12 의 1/3 수준이다. 에포크 4→8 동안 11% 만 늘었다(cosine 후반).
  - 변화율은 블록 41 이 0.33% 로 가장 크고 앞 블록은 0.13~0.18% 다. 참고 슬라이더와 반대 모양이다.
  - loss 가 0.134→0.122 로 거의 그대로다. + 쪽은 − 그림을 보지 못해 쌍마다 다른 차이는 맞힐 수 없기 때문이다.
  - 우리 down 초기화(kaiming)는 행 노름 0.59 로 참고(1.0)보다 작아, AdamW 에서는 실효 학습률이 1.7배 작은 것과 비슷하다.
- 그림 쌍 3차 실패(2026-11-08, 22쌍, 880스텝, rank 16/**16**, AdamW 2e-4 **constant**, diff, s 0.5, 어텐션만, 블록 0~33, σ 0.6~1.0, 5.57 s/step, avr_loss 0.114):
  - 학습량을 늘렸더니 화풍 변화는 커지고 간격은 전혀 생기지 않았다. 학습량이 아니라 자료가 원인이다.
  - 쌍을 재 보니 − 그림(`Na.png`)이 다리만 고친 것이 아니라 그림 전체를 다시 그린 것이다. 위치 이동·확대는 거의 없지만, 다리와 무관한 머리 쪽(위 1/3)도 평균 절대 차가 0.02~0.10 으로 그림 전체(0.03~0.12)와 비슷하다. 차이 지도에서도 얼굴·머리카락·몸통 선이 모든 쌍에서 함께 다르다.
  - 머리 쪽 밝기·채도·선 세기 차이는 쌍마다 방향이 제각각이다(같은 부호 11~15/22). 일정한 화풍이 아니라 쌍마다 다른 다시 그림이고, 학습이 길수록 이것을 외워 +2 에서 옷·얼굴 세부가 바뀐다. 다리 차이는 그 안에 묻힌다.
  - 대책: − 그림을 + 그림에서 다리 부분만 고치고, 나머지는 + 그림 픽셀을 그대로 써야 한다(인페인트 후 마스크 합성). 머리 쪽 차이가 0 에 가까워야 한다.
- 마스크 합성(`slider_pair_mask` off/auto/file, `slider_pair_mask_keep` neg/pos, `slider_pair_mask_top`·`_bottom` 비율, 2026-11-08): 묶음을 만들 때 마스크 밖을 기준 그림 픽셀로 채운다(`Image.composite`, 경계는 가우시안 폭의 1%). 마스크 파일은 쌍 그림 이름 + `_mask`(밝기, 투명 그림이면 알파). auto 는 파일이 없는 쌍에서 `|+ − −|` > 20 인 픽셀이 8px 칸의 30% 이상인 칸만(다시 그려진 가는 선은 못 넘음) 세로 범위 안에서 4칸 넓히고 틈을 메운다. 묶음 서명에 마스크 옵션·파일이 들어가 바뀌면 다시 만든다. 메타데이터 `ss_slider_pair_mask`. 기본은 off 이고 프리셋은 건드리지 않는다(자료를 만든 방법에 따름).
  - 실제 22쌍, auto 45~100%: 마스크 넓이 25~55%, 머리 쪽 차이 0.02~0.10 → 0, 범위 안 차이는 82~99% 유지. 경계 띠의 선 세기는 두 원본 중 큰 쪽의 78~92% 로 이중 선이 생기지 않았다. 2쌍 2스텝 학습이 오류 없이 돌았다. 효과는 아직 실제 학습으로 비교하지 않았다.
  - 범위 안의 다시 그려진 차이(옷·손 등)는 auto 로는 남는다. 더 줄이려면 마스크 파일로 다리 사이·윤곽만 칠한다.
- 곡선 경계(2026-11-09, `SEAM_VERSION = 2`): 처음 방식은 범위 위쪽을 일직선으로 자르고 바뀐 칸을 4칸 넓혀서, 실제 경계가 허리를 가로질러 배꼽 두 개·허리선 조각·끊긴 팔·반투명 띠가 생겼다(사용자 스크린샷, "이중 선 없음"은 선 세기만 잰 것이라 이것을 놓쳤다). 이제 auto 는 범위 끝 높이 ±10%(`SEAM_WINDOW`) 안에서 4px 칸(`SEAM_CELL`) 경로를 최소 비용으로 찾는다(열마다 위아래 1칸, `SEAM_STEP` 2, 지정 높이에서 멀어지면 `SEAM_DRIFT` 0.5/칸). 비용은 경로가 지나는 칸의 차이 + 경계 바깥에 남는 바뀐 칸(8px 칸 30% 기준, `SEAM_OUTSIDE` 0.3)이다. 바깥 비용이 없으면 15번 쌍처럼 경로가 두 배꼽 사이 맨살을 지나 위는 `N`, 아래는 `Na` 의 배꼽이 함께 남는다(경계 위 차이만 보면 안 되는 이유). 넓힌 칸도 경계를 넘지 않게 띠(`_band`)로 자른다.
  - 22쌍(55~100%) 경계 띠 어긋남: 일직선 0.9~18.0% → 곡선 0.6~12.6%. 3% 이상은 2·3·4·7(빨강, 몸통 전체를 다시 그린 쌍: 경계가 창 끝까지 올라가 가슴이 겹침)·12·13(노랑). 15번은 배꼽 하나가 됐다. 바깥 비용 때문에 마스크 넓이는 20~46% → 23~52% 로 늘었다. 묶음 22개 만들기 7초.
  - 점수 `seam_score` 는 경계 띠(마스크 5~95%)에서 두 원본 차이 > 38 인 픽셀 비율이다. 넓이 비율이라 배꼽처럼 작은 겹침은 점수에 거의 안 나타난다(바깥 고리를 더해도 3.0→3.4). 점수는 거르는 용도이고 판단은 "경계선" 보기로 눈으로 한다. 학습 로그에 3% 이상인 쌍을 `slider pairs: seam mismatch >= 3%` 줄로 남긴다.
  - 몸통 비율·자세가 바뀐 쌍은 경계를 어디에 두어도 맞지 않는다. 빼는 것이 답이다(쌍 제외 기능).
- 그림 쌍 4차 실패와 진짜 원인(2026-11-08 20:59 학습, 2026-11-09 분석): 3차 설정 + 마스크 auto 55~100%. +2 에서 허벅지·무릎이 오히려 붙고 구도도 바뀌었다(사용자 그림 2쌍).
  - 묶음 22개의 아래 40% 에서 몸 안쪽 배경(다리 사이) 넓이를 재니 21/22 쌍에서 − 쪽(`Na.png`)이 더 넓었다(차이 −0.3~−9.2%, 그림 넓이 기준). 눈으로 봐도 `N.png` 는 허벅지가 붙어 있고 `Na.png` 는 간격이 있다. **+·− 가 거꾸로 학습됐다.** 지금 LoRA 는 −2 에서 간격이 날 것으로 예상한다(확인 안 함).
  - 원인: 11-08 에 a·b 두 폴더를 한 폴더 + 이름순으로 바꾸면서 `slider_pair_first` 기본 pos(이름순 앞 = +)가 되었고, 사용자의 이름 규칙은 `N.png` 다음 `Na.png` 라 앞이 간격 없는 쪽이었다. 두 폴더였던 2차(8쌍)는 +2 에서 간격이 조금 생겼으므로 3·4차만 거꾸로다. 3차의 "다시 그림이 원인" 진단은 일부만 맞다.
  - 조치: 프로필에 `slider_pair_first = "neg"`(이제 + = `Na.png`). 마스크 밖 기준 `keep = neg` 는 `N.png` 다. `N.png` 가 LoRA 없는 그림이 아니면 `pos` 로 바꾼다.
  - 사용자 확인(11-09): 사용자는 처음부터 "앞 = −, 뒤 = +"(N = 원본, Na = gap LoRA +2)로 알고 배치했다. 지금 LoRA 를 −2 로 걸면 불완전하지만 간격이 생겼고, 팔을 든 그림에서는 수영복 끈·배꼽 장식 같은 세부도 바뀌었다. 그래서 기본값을 neg 로 바꿨다(`moss_slider.py`·`slider_pairs.py`·`moss_ui.py` 대체값·화면 선택지 순서와 `d`). 키가 없는 설정은 이제 앞이 − 다.
  - avr_loss 는 처음부터 끝까지 약 0.04 로 거의 그대로였다(마스크 없는 3차는 0.11). diff 목표에서는 loss 가 학습 여부를 보여 주지 못한다.
  - 학습 샘플 프롬프트(넓은 바지, 뒷모습)로는 다리 간격을 판단할 수 없다. 다리가 보이는 프롬프트를 넣는다.
  - 자료를 만든 방법(사용자): 같은 시드로 예전 gap LoRA 를 +2 로 건 그림과 LoRA 없는 그림. 어느 파일이 어느 쪽인지는 듣지 못했다(아래 4차 참고). 확산 샘플링은 초반 몇 스텝이 조금만 달라도 뒤 과정이 갈라져 세부가 다시 그려지므로(구도·위치는 유지), 다리 외 차이는 이 궤적 차이와 그 LoRA 의 부작용이다. 같은 시드라 위치가 맞으므로 마스크 합성이 그대로 통한다.
- 그림 쌍 5차(2026-11-09, `moss261109_thigh_gap2`, 16쌍 × 반복 20 × 10에포크 = 3200스텝, 배치 1, rank 16/8, Muon 2e-4 cosine, diff s 0.5, 어텐션만, 뒤 블록 제외 0, σ 0.6~1.0 uniform, 마스크 auto 55~100%, 2.95 s/step, avr_loss 0.029): 사용자 판단 "완전 실패는 아님". 화풍·구도 영향이 작고 간격이 확실히 보이지만 학습 자료 간격의 절반도 안 되고, 배율 2 에서 이상한 노이즈.
  - 가중치: 블록 34~41 이 ‖ΔW‖² 의 40%(블록 41 혼자 13%), 에포크 1 22% → 5 34% → 최종 40% 로 뒤 블록에 쏠렸다. ‖ΔW‖ 2.98 → 6.99 → 7.78.
  - 생성 실험(`experiments/slider_noise/run_noise.py`, 합치지 않은 LoRA 로 스텝·블록마다 배율, 896×1152, 30스텝, shift 5, CFG 3, 프롬프트 2 × 시드 2, `analyze_noise.py` 격자): "노이즈"는 잡티가 아니라 하체가 반투명하게 바래는 번짐이고 배율 3 이면 물감 얼룩처럼 무너진다. 생성기 σ 일정은 shift 5 라 σ ≥ 0.6 이 30스텝 중 23스텝이다.
    - LoRA 를 앞쪽 스텝(σ ≥ 0.8 = 17스텝, σ ≥ 0.9 = 11스텝)에만 켜도 번짐은 그대로다 → 뒤쪽 스텝 문제가 아니고, 생성 때 스텝 나누기로는 고칠 수 없다. 번짐은 노이즈가 많은 단계에서 배치에 이미 들어간다.
    - 뒤 블록(34~41)을 끄면 배율 2 의 번짐이 크게 줄지만 변화량도 절반 가까이 줄고 간격도 약해진다(그림에 따라 다름).
    - 해석(추정): diff 목표는 픽셀 차이 `x− − x+` 의 기대값이라, 쌍마다 다리 위치가 다르면 "안쪽 다리를 지우고 바깥에 다리를 더하는" 흐린 평균을 배운다. 배율을 키우면 이 평균이 더해져 다리가 반투명해진다. 뒤 블록이 이 픽셀 단위 칠하기를 많이 맡는다.
- 최적값 찾기 실험(2026-11-09~, `experiments/slider_noise/`): `campaign.py` 가 `queue.json` 항목마다 `profiles/exp/<이름>/` 프로필 → 학습(결과 `output/exp/`, 로그 `campaign/logs/`) → `eval_lora.py`(모델 한 번 로드, LoRA 를 합치지 않고 바꿔 끼움, 프롬프트 3 × 시드 2 × 배율 1·1.5·2, 원본 `campaign/eval/base/`) → `summarize.py`(`campaign/summary.txt`) 를 돌린다. 지표: 간격 = 아래 40% 몸 사이 배경 증가 %p, 번짐 = 아래 절반 옅게 바랜 픽셀(밝기 > 0.85, 채도 0.03~0.2) 증가 %p, 위쪽 = 위 45% 평균 픽셀 변화. 지표는 거르는 용도이고 판단은 격자 그림(`<LoRA>_grid.png`)으로 한다(다리가 지워져도 간격 지표는 커진다).
  - 1단계 결과: 차이 배수 1.0 + 뒤 블록 제외 8 은 16쌍(tg_A)·비슷한 5쌍(tg_C5) 모두 "다리를 흰 배경으로 지우기"를 배웠다. A 는 2에포크(480스텝)부터 하체가 하얗게 바래고 5에포크에서 하체가 사라짐, C5 는 피부가 하얘지고 얼굴·화풍까지 자료 쪽으로 바뀜(5쌍 과적합). 원인(추정): + 그림은 다리 사이가 흰 배경이고 다리도 가늘어 픽셀 차이의 평균이 "하얗게". 차이 배수 2·σ 0.8~1·블록 0~25·rank 4·AdamW 실험은 같은 문제라 취소.
  - + 쪽 피부색: 16쌍 평균 RGB +1/+4/+4(+ 가 약간 밝음), 쌍마다 방향이 반반이지만 5·6·14·23번은 밝기 +8~18·채도 −5~−19 로 + 쪽이 확실히 옅다(예전 gap LoRA +2 의 부작용).
  - 2단계: `--slider_pair_center`(새 옵션, 두 그림이 다른 칸 안에서 diff 목표의 채널별 평균을 뺌 = 통째로 밝게 성분 제거). tg2_s05c(배수 0.5 + 중심, 뒤 블록 제외 8): 2에포크(480스텝)는 깨끗하지만 간격도 거의 없고, 3에포크부터 하체가 하얗게 바래 5에포크는 A 와 비슷하게 무너짐 → 중심 맞추기로는 못 막는다. 나머지 2단계는 취소.
  - **diff 목표의 근본 문제(추정, 3단계에서 확인 중):** + 쪽 LoRA 는 이미 + 구도(다리 벌림)가 들어 있는 `x+ₜ` 를 입력받는다. 목표 `f0(x+ₜ)+s·D` 에서 x̂ 이동은 `s·σ·((x+ − x−) − (x̂+ − x̂−))` 꼴이라, 원본 모델이 입력에서 이미 아는 큰 구도 차이는 빠지고 세부(고주파) 차이만 남는다. 노이즈가 많을 때 세부의 자리를 알 수 없으니 평균인 '하얗게 바래기'를 배우고, 생성 때 필요한 '붙은 다리 구도 → 벌린 구도'는 배울 기회가 없다.
  - 3단계 `slider_pair_loss = "cross"`(새 방식): +1 은 `x−ₜ`(다리 붙음)를 입력받아 목표 `f0(x−ₜ) + s·(x− − x+)`, −1 은 `x+ₜ` 를 입력받아 `f0(x+ₜ) − s·(x− − x+)`. 같은 노이즈에서 이상적 속도 차이가 `v+ − v− = x− − x+` 이므로 s = 1 이면 정확히 반대쪽 그림의 속도이고, x̂ 이동은 σ 배라 노이즈가 많은 구도 단계에서 크게 작동한다. `slider_pair_center` 도 함께 쓸 수 있다. 화면 선택지에는 아직 없다(설정 파일 키로만).
  - cross 결과(tg3_x05, tg4_x05 60스텝 간격): 120스텝부터 번짐 +6%p, 180스텝에 피부 전체가 옅어지고 그림체가 바뀌지만 전신 그림에서 다리 벌림(구도 변화)도 보인다. diff 보다 빨리 무너진다(기준 예측 차이를 빼지 않아 편집 크기가 그대로).
  - 자료 측정(2026-11-09, `pair` 16쌍 묶음): 위 45% 차이는 마스크 끈 17·25·28 포함 전부 0.000(자료가 이미 다리만 바뀐 그림). 바뀐 픽셀 중 피부→피부 픽셀에서 + 쪽이 11/16 쌍 더 옅다(5·23번 G·B +44~53, 20·24·14번 +20~34, 채도 −8~−20). 쌍 평균 편집 그림은 다리 사이를 흰색·청록(피부색을 빼는 방향)으로 칠하는 흐린 띠다. 캡션은 모든 쌍이 `1girl` 뿐이다.
  - 해석(추정): 노이즈가 많은 구간에서 쌍마다 다른 차이를 MSE 로 맞추면 LoRA 는 입력과 무관한 평균 편집(하체를 옅게)을 배운다. 의도한 간격(피부→배경)과 예전 gap LoRA 의 옅은 피부가 같은 방향이라 함께 커진다. 평가는 CFG 3 이고 LoRA 가 빈 프롬프트(uncond)에도 걸리는데, 학습은 `1girl` 조건뿐이라 두 쪽 효과가 다르면 CFG 가 편집을 키울 수 있다(확인 안 함).
  - `venv\Scripts\python.exe` 는 uv 런처라 실제 파이썬을 자식으로 띄운다. 프로세스 목록에 campaign.py·eval_lora.py 가 2개씩 보이는 것은 부모·자식이지 중복 실행이 아니다(ParentProcessId 로 확인). campaign.py 에는 잠금이 없어 진짜로 두 번 띄우면 같은 항목을 함께 돈다. 대기열을 바꾸려고 학습을 죽인 항목은 상태가 `failed`(종료 코드 1, 로그가 몇 스텝에서 예외 없이 끊김)로 남는다.
  - 3·4단계 결과: cross 0.5 는 1에포크(240스텝) 깨끗하지만 2에포크부터 흐려져 3에포크에 그림 전체가 안개처럼 무너짐(보이지 않는 반대쪽 세부까지 맞히려다 평균=흐림). cross 1.0 + rank 4 도 120스텝부터 구도·화풍 변화, 360스텝 이후 붕괴. 짧게(60·120스텝) 학습한 것을 배율 3·4·6 으로 써도 간격 대신 피부·하체가 옅어짐 → **원래 16쌍 자료가 가장 먼저 가르치는 방향이 '옅게'**다. 설정으로는 못 고친다.
  - 5단계(전환점): `gen_pairs_inpaint.py` 로 깨끗한 쌍을 만든다. 원본 모델로 '다리 붙임' 그림(−, `N.png`)을 만들고, 같은 시드·같은 노이즈에서 45% 아래만 σ 1.0 부터 '다리 벌림' 프롬프트(CFG 5)로 다시 그리며 매 스텝 마스크 밖을 원래 궤적으로 되돌린다(+, `Na.png`, 마스크 `N_mask.png`). σ 0.75·0.92 에서 시작하면 다리가 거의 안 바뀐다(원본 모델은 프롬프트만으로 다리 자세를 잘 안 바꿈). 32쌍 16분. 화풍·피부색이 같고 차이는 하체에만 있다.
  - tg5_d05(gen3 32쌍, diff 0.5, 뒤 블록 제외 8, σ 0.6~1, 마스크 file): **처음으로 바래기·흐림 없이 다리가 벌어졌다.** 256스텝에서 배율 1·1.5·2 가 단계적으로 커지고, 384스텝부터는 배율 1 에서도 효과가 다 나와 단계가 없어진다. 남은 문제: 배율이 크면 인물·머리색·구도가 바뀜(위쪽 변화 13~27), 자세가 발끝이 벌어지는 V 자(생성 프롬프트 탓).
  - 6·7단계와 결론(2026-11-09 중단): σ 0.6~0.9 는 간격이 전혀 안 생김(다리 자세는 σ 0.9 이상에서 정해짐). cross 는 깨끗한 쌍에서도 그림이 옅고 흐려짐. **최선: 평행 다리 프롬프트(`--legs parallel`)로 만든 48쌍(`slider/pair_gen4`) + diff 0.5 + 뒤 블록 제외 8 + σ 0.6~1 + 마스크 file, 256스텝(`output/exp/tg7_d05-step00000256`)**: 깨끗하고 인물 변화가 가장 작으며(위쪽 10.6~14.0) 간격은 중간. 384스텝 이상은 배율 1 에서 효과가 다 나와 단계가 없어지고 인물 변화가 커진다. 종합 보고: `experiments/slider_noise/REPORT.md`.
  - **사용자 판정(2026-11-10): 생성 쌍(gen3·gen4)은 근본적으로 잘못된 자료, tg5·tg7 은 쓸모없음.** 원하는 것은 단순 thigh gap 이 아니라 다리가 거의 골반 끝에 붙을 만큼 넓게 벌어지고 **평행으로 내려오는** 자세인데, 생성 쌍은 단순 spread legs(V 자)였다. 또 하반신만 σ 1.0 부터 다시 그리고 상반신은 원래 궤적으로 고정한 합성이라 상·하반신이 따로 노는 그림이 대부분이었다. 사용자의 5차(gap2)는 부작용(손목 끈 같은 없던 물건, 머리·비율·채색 변화)이 있지만 자료를 반영했다. 사용자 쌍과 비교한 실제 결과(원본 / gap2 / tg7 / tg5, 카우보이 샷): gap2 만 사타구니 아래 간격이 분명했다.
  - 교훈: 자료를 새로 만들 때는 지표(간격 넓이·번짐)보다 먼저 **사용자 쌍과 같은 종류의 변화인지**를 나란히 놓고 확인한다. 인페인팅 합성은 경계 위아래가 같은 자세·같은 몸인지 눈으로 본다. 결과 모음: `experiments/slider_noise/gallery.html`(`make_gallery.py`).
  - **사용자 판정(2026-11-10): `tg_A` 가 원하던 결과**("gap2 의 애매한 성능과 이상한 노이즈 둘 다 없으면서 원본에 가깝다", ComfyUI 에서 원본/gap2/tg_A 비교). 설정: 사용자 쌍 16개(마스크 auto 55~100% + 직접 그린 마스크 파일 + 쌍별 끔 3개), diff, **차이 배수 1.0, 뒤 블록 제외 8**, 어텐션만, σ 0.6~1.0 uniform, rank 16/8, Muon 2e-4 cosine, 배치 1, 반복 15 × 5에포크 = 1200스텝(2.61 s/step, 52분). 5차(gap2)와 다른 점은 차이 배수 0.5→1.0, 뒤 블록 제외 0→8, 3200→1200스텝.
  - **내 자동 평가(`eval_lora.py`)는 tg_A 를 "하체를 하얗게 지우는 실패"로 판정했다 → 평가 방식이 사용자 ComfyUI 사용과 맞지 않았다.** 내 평가: int8 DiT + 합치지 않은 LoRA, 30스텝 Euler, flow shift 5, CFG 3, uncond skip layer 22, 프롬프트 3개(1980·90년대 애니 수영복). 어느 파일·배율·샘플러였는지 확인해 평가를 맞춰야 이후 실험 판단을 믿을 수 있다. 그 전까지 자동 지표·격자로 내린 "실패" 판정(특히 차이 배수 1.0 계열)은 다시 봐야 한다.
  - 사용자 ComfyUI 조건(2026-11-10): dpmpp_2m + beta57, 50스텝, CFG 3.5, shift 노드 없음, sft bf16 모델, nako 파워 로라 로더 + `SimpleLoraLoaderMoss`, 네거티브 `(worst quality:2), (low quality:2), horror, geometry, bad prompt, long fingers, big hands, censored, cartoon, ugly, bad anatomy`. ComfyUI 는 shift 노드가 없으면 모델 기본값을 쓰고 MOSS 는 `supported_models.MOSSImage.sampling_settings["shift"] = 5.0` 이라 내 평가(shift 5)와 같다. ComfyUI 는 LoRA 를 bf16 가중치에 그냥 반올림해 합치지만(`comfy.float.stochastic_rounding` 은 bf16 이면 단순 `.to(bf16)`), tg_A·gap2 로 재 보니 합친 뒤 ΔW 크기 101~103%, 방향 일치 0.89~0.99(배율 1~2) 라 약해지지 않는다(GPU-003 처럼 사라지지 않음) → 평가 불일치의 원인이 아니다. 남은 후보: 샘플러·스케줄러(beta57), CFG·네거티브, 내 평가의 uncond skip layer 22, 프롬프트, 사용 배율·파일, 로더 노드의 q/k/v 처리.
- 그림 쌍 실측(2026-11-07, 512, 배치 2, rank 32/16, AdamW 1e-4, 합성 쌍 8개 = 원본 / 가우시안 흐림): 1.0 s/step, 150스텝 오류 없음. 75스텝부터 −1 은 흐림, +1 은 더 선명·세밀해졌고 학습에 없는 고양이 프롬프트에도 같은 효과가 났다. 다만 ±1 에서 구도도 원본과 달라졌다. 흑백 그림으로 원본/흑백 쌍을 만들면 두 그림이 같아 배울 것이 없다(쌍 미리보기의 차이 강조로 확인).
- 방식(프롬프트): 데이터셋 그림에 노이즈를 넣고 LoRA 를 끈(배율 0) 원본으로 중립·+·− 프롬프트 예측을 받아 `목표 = 중립 ± g × (+ − −)` 를 만든 뒤 중립 예측의 평균·표준편차로 맞춘다(샘플별, ai-toolkit 은 배치 전체). 배율 +1·−1 로 켠 중립 프롬프트 예측을 각 목표에 맞춘다. 캡션은 쓰지 않는다. 원본 모델이 두 프롬프트를 구분해 그릴 수 있어야 한다.
- 노이즈 구간(`slider_sigma_min`·`slider_sigma_max`, 두 방식 공통, 기본 0~1): `SliderMixin._noisy` 가 타임스텝 탭 분포로 σ 를 뽑은 뒤 `lo + σ × (hi − lo)` 로 옮기고 timesteps(= σ × 1000)·노이즈 입력을 다시 만든다(sd-scripts SD3 의 min/max_timestep 과 같은 선형 방식). MOSS 경로(`flux_train_utils.get_noisy_model_input_and_timesteps`)는 `min_timestep`/`max_timestep` 을 무시하므로 따로 만들었다. 이 경로에서는 `ip_noise_gamma` 를 쓰지 않는다. 기본 분포(truncated_logit_normal −1.09/0.95)로 0.6~1.0 이면 평균 σ 약 0.89 라 고르게 쓰려면 uniform. SNR 기준 SDXL timestep 500 ≈ σ 0.62, 700 ≈ 0.77, 999 ≈ 0.94. 메타데이터 `ss_slider_sigma_range`. 단위 검사(실제 스케줄러)와 두 방식 짧은 학습(4·2스텝, 0.6~1.0)이 오류 없이 돌았다. 효과는 아직 실제 학습으로 비교하지 않았다.
- 참고 슬라이더 `thigh_gap.safetensors`(SDXL, Illustrious) 메타데이터: ADDifT 그림 쌍(`ss_image_pair_training`, addift_scale 2), 2쌍(cowboy shot 정면·뒤) × 반복 60, timestep 500~1000, rank 4 / alpha 1, Lion 2e-4 + LoRA+ 16, 120스텝. −2~2 로 쓰는 것은 rank 4/alpha 1 로 1칸을 작게 만든 덕이다.
- 사용자 실측(2026-11-07): 프롬프트 방식 `thigh gap`/`thighs pressed together` 는 다리를 붙인 채 생기는 틈(체형)을 배워 서 있는 다리 간격이 안 됐고, 원본의 `legs apart` 도 발끝으로 갈수록 V 자로 벌어질 뿐 골반부터 평행하게 벌어지지 않는다. 이런 자세 차이는 그림 쌍 방식으로 한다. 도움말 예시에서 `thigh gap` 을 뺐다.
- 그림 쌍 1차 실패(2026-11-08, 8쌍 × 반복 10, 400스텝, rank 16/8, AdamW 2e-4, σ 0.6~1.0): 간격은 그대로이고 얼굴·질감이 바뀌며 그림이 무너졌다. 가중치를 보면 변화의 73% 가 FFN(블록 24~33·39~41)에 있고, 앞 블록 어텐션 변화는 0.16~0.23% 뿐이다. 원인으로 추정하는 것: 지금 손실은 쌍의 각 그림을 그대로 복원하는 것이라, 원본 모델이 그 그림들에서 내는 공통 오차(얼굴·화풍)까지 목표에 들어간다. ADDifT 처럼 원본 모델 예측과의 **차이**를 목표로 하면 공통 부분이 빠진다(같은 노이즈라 v+ − v− = x− − x+).
- 참고 MOSS 슬라이더(`D:/AI/#shared/models/lora/moss` 의 Waist·Thighs·Hips·Abs `_SldierMoss`, 메타데이터 없음, 웹에서 출처 못 찾음): rank 16/alpha 8 에 **어텐션만**(q·k·v·o, FFN 없음) 학습했다. ComfyUI 용 `proj_qkv`(rank 48/alpha 24)는 q·k·v 를 정확히 이어붙인 사본이다. 네 파일의 down 이 같은 초기값이다(코사인 0.93~0.99). 행 노름 1 의 직교 초기화이고 고정 시드이며 거의 학습되지 않았다. 변화량 ‖ΔW‖/‖W‖ 는 앞 블록에서 가장 크고 뒤로 갈수록 준다(Waist 1.5→0.3%, Thighs 0.8→0.15%). 서로의 ΔW 는 거의 직교한다(코사인 0.01~0.07).
- sd-scripts 의 `train_leco.py`·`sdxl_train_leco.py` 도 슬라이더(`[[targets]]`)를 지원하지만 SD1.x·SDXL 전용이고 부분 디노이즈(그림 없음) 방식이다. ai-toolkit `extensions_built_in/concept_slider` 는 MOSS 를 지원하지 않는다.
- **체크포인팅 함정:** non-reentrant 체크포인팅은 역전파 때 순전파를 다시 하므로 LoRA 배율을 바꾸기 전에 그 배율의 역전파를 끝내야 한다. 그래서 +1(과 기준 프롬프트) 은 `get_noise_pred_and_target` 안에서 `accelerator.backward` 하고, −1 예측만 돌려줘 학습 루프가 역전파한다(배율 −1 유지). 블록 스왑은 막는다.
- 기록되는 loss 는 `post_process_loss` 에서 +1·−1 평균으로 바꾼다(기울기는 그대로).
- 샘플: `slider_sample_multipliers`(기본 `-1,1`)마다 같은 시드(프롬프트에 없으면 `seed + 번호`)로 만든다. `sampling.load_prompts`·`_sample_image_inference` 를 샘플 동안만 바꿔 끼우고 파일 번호는 `프롬프트 × 배율 수 + j` 다(결과 탭 이름 규칙 유지).
- 설정 파일의 모르는 키는 sd-scripts 가 오류 없이 받으므로 `train_moss.bat` 은 `slider = true` 를 무시하고 일반 학습을 한다(`analyze()` 가 알림).
- 실측(2026-11-07, 512, 배치 2, rank 32/16, AdamW 1e-4, DiT INT8·FA2, 그림 4장): 1.19 s/step, 200스텝 오류 없음. 배율 0 샘플은 원본과 같고 ±1 은 원본을 사이에 두고 반대로 바뀐다. 다만 "smiling/frowning" 시험에서 표정만이 아니라 머리색·인상도 함께 바뀌었다(기준 프롬프트 없음, 짧은 학습). 실제 슬라이더 품질은 아직 확인하지 않았다.

## 참고: Fizgig (github.com/shootthesound/Fizgig, Apache-2.0, 2026-11-09 v9.3.2 분석)
- MOSS 그림 쌍 슬라이더(`moss_image/driver.py training_loss`, Krea 2 방식): +1 은 + 그림, −1 은 − 그림을 **각자 그대로 복원**(목표 `noise − x0`, 극마다 노이즈·t 따로)하고, 토큰별 오차에 `|x+ − x−|`(latent 채널 평균) ÷ 평균(최대 8) 가중을 곱해 평균 1로 맞춘다(`slider_diff_weight` 1 = 차이에만 집중, 0 = 일반 복원). 우리 diff(원본 예측 기준 차이)와 다르다. MOSS 슬라이더 프리셋: rank 8, 2e-4, 20에포크, 1MP, Muon.
- 미리보기·ComfyUI 기준(그들 측정으로 ComfyUI 와 같은 그림): SFT 모델, res_multistep + simple(shift 5), 30스텝, CFG 4, SLG 22번 블록(앞 절반), 네거티브 `worst quality, bad anatomy, watermark, jpeg artifact`, VAE `flux2-vae_small`(점 무늬가 덜함). 빠른 미리보기: Base + lodestones 8스텝 Turbo LoRA 0.6 + "SFT look" LoRA 1.5, 8스텝 CFG 2. int8 SFT 에는 `LoraLoaderBypassModelOnly`(재양자화 반올림 없음).
- 일반 LoRA: Clean-end share(σ < 0.5 스텝 비율을 logit-normal 평균으로 맞춤, 기본 Slide `30:7:60:8:3`), 마스크 학습 + masked prior preservation(마스크 밖은 LoRA 0 예측에 맞춤, OneTrainer 방식), EMA 0.98, 블록 22 포함 모든 Linear 학습. MOSS 인물 특징은 블록 24~35(그들의 Profiler 측정).
- 이 내용은 그들의 문서·코드에 적힌 것이고 우리가 재 보지 않았다.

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

## 자기개선 워크플로 (필수)
버그 수정·코드 변경 후 CLAUDE.md를 업데이트한다.
- 새로운 라이브러리·API 특성 발견 → 주의사항 섹션에 기록
- 반복된 실수 → "반복 실수 패턴" 테이블에 원인·예방책 추가
- 구조 변경 → Architecture 섹션 갱신

## 반복 실수 패턴
| 패턴 | 원인 | 예방책 |
|------|------|--------|
| 진행률이 엉뚱한 값(1562/1562)으로 표시 | `steps:` 정규식이 `timesteps:` 진행바에도 매칭 | 단어 경계 lookbehind `(?<![A-Za-z_])steps:` |
| 샘플 생성 중 진행률이 6/30 으로 표시 | 공백이 앞에 있는 `Denoising steps:` 는 위 lookbehind 를 통과 | `(?<!Denoising )` 추가. 파서를 고치면 실제 로그를 다시 넣어 `total` 분포를 확인 |
| 새 엔드포인트가 404, 두 번째 UI 서버가 에러 없이 뜸 | Windows 에서 `http.server` 의 `SO_REUSEADDR` 가 같은 포트 이중 바인딩을 허용 → 요청이 먼저 켠(옛 코드) 서버로 감 | `allow_reuse_address = False` + 바인딩 실패 시 안내 후 종료. 테스트는 다른 포트(7866)로 |
| "하위 폴더 포함"을 켜면 학습이 시작 단계에서 실패 | 다른 kohya 도구의 `--recursive` 를 보고 스키마 확인 없이 UI 항목을 만듦 | 설정 항목 추가 전 `library/config_util.py` 스키마 확인, `ConfigSanitizer(True, True, False, True).sanitize_user_config` 로 실제 검증 |
| 배치 4 인데 INT8 카드가 "큰 차이 없음" | 배치 1 실측 기준을 스텝 수로 판단. 줄어드는 시간은 처리 이미지 수에 비례 | 속도·시간 판단은 스텝 대신 이미지 수(스텝 × 배치)로 |
| 썸네일 칸이 겹쳐 앞 칸이 클릭되지 않음 | `aspect-ratio` 칸을 담은 격자에 `overflow: auto` 와 고정 높이(`flex: 1`)를 같이 주면 행이 눌림 | 스크롤은 바깥 요소가 맡고 격자는 내용 높이로 둔다 (UI-006) |
| 화면에서 캡션 드롭아웃을 바꿔도 학습에 반영되지 않음 | TE 캐시에 값이 저장되고 유효성 검사는 값을 비교하지 않음 | 캐시에 저장되는 설정은 바꿀 때 재생성 여부까지 코드로 확인, 다르면 `analyze()` 로 경고 |
| 슬라이더가 반대로 학습됐는데 "자료 품질" 탓으로 진단 | 자료 구조(폴더→이름순)를 바꾼 뒤 +·− 방향을 확인하지 않음. 사용자 설명으로 어느 파일이 + 인지 추정함 | 쌍 자료가 바뀌면 목표 특징(예: 다리 사이 배경 넓이)을 + 와 − 에서 직접 재서 방향부터 확인 |
| 마스크 합성을 "이중 선 없음"으로 검증했는데 배꼽 두 개·끊긴 팔이 있었음 | 경계의 선 세기 같은 픽셀 통계만 재고 합성 그림을 크게 보지 않음. 넓이 비율 점수는 작은 겹침을 못 잡음 | 합성·편집 결과는 경계를 그려 넣은 그림을 실제 크기로 여러 쌍 눈으로 확인. 점수는 거르는 용도로만 |
| 직접 만든 학습 자료가 사용자가 원한 속성과 다른 종류였음(spread legs vs 골반부터 평행한 넓은 간격) | 자료를 지표(간격 넓이·번짐)로만 평가하고 사용자 쌍과 나란히 비교하지 않음. 합성 경계의 상·하반신 불일치도 놓침 | 자료를 만들거나 바꾸기 전에 사용자 예시 쌍과 나란히 놓고 같은 변화인지 사용자에게 확인받는다 |
| LoRA 비교 PSNR 이 전부 8dB 대 | 확산 샘플링은 가중치가 조금만 달라도 구도가 갈라짐 → 픽셀 PSNR 은 품질 지표가 못 됨 | 시드만 바꾼 기준선(C)과 상대 비교 + ΔW 직접 비교 + 눈 확인 |
