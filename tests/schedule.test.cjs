// node --test tests/schedule.test.cjs
// 서버와 학습 프로세스를 띄우지 않고 학습 길이 카드의 실제 계산 코드를 실행한다.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { runInNewContext } = require("node:vm");

const html = readFileSync(join(__dirname, "..", "moss_ui.html"), "utf8");
const code = html.slice(html.indexOf("function stepsEstimate()"), html.indexOf("function saveEpochs("));

function plan(folders, epochs, batch = 1, { dop = false, slider = false } = {}) {
  const S = {
    cfg: { max_train_epochs: String(epochs) },
    ds: { dataset: { batch_size: String(batch) }, subsets: folders.map(([, n], i) => ({ image_dir: i, num_repeats: String(n) })) },
    check: { dataset: { subsets: folders.map(([n], i) => ({ image_dir: i, ok: n != null, num_images: n })) } },
  };
  const { stepsEstimate, seenVerdict, subEstimateText, EST_VIEWS } = runInNewContext(
    code + "\n({ stepsEstimate, seenVerdict, subEstimateText, EST_VIEWS })",
    { S, dopOn: () => dop, isSlider: () => slider, isPairMode: () => false }
  );
  const e = stepsEstimate();
  return { ...e, advice: seenVerdict(e), row: i => subEstimateText(e.subs[i], e), totalText: EST_VIEWS.total(e) };
}

test("완료 기록의 장당 노출과 소규모 실험", () => {
  for (const [n, r, epochs] of [[98, 4, 16], [181, 2, 26], [615, 2, 16], [1829, 1, 30], [10, 4, 16]]) {
    assert.match(plan([[n, r]], epochs).advice, /추천 범위/);
  }
  assert.match(plan([[615, 3]], 20).advice, /많은 편/);
  assert.match(plan([[600, 1]], 16).advice, /적은 편/);
});

test("다른 반복을 유지할 때 공통 에포크와 균등 반복을 구분한다", () => {
  const e = plan([[4, 4], [198, 5]], 18, 2, { dop: true });
  assert.equal(e.batch, 1);
  assert.equal(e.total, 18108);
  assert.match(e.advice, /12에포크/);
  assert.match(e.advice, /반복 3회/);
  assert.match(e.row(0), /72회/);
  assert.match(e.row(1), /90회/);
  assert.match(plan([[4, 4], [198, 5]], 12).advice, /추천 범위/);
});

test("평균이 범위 안이어도 소수 폴더의 높은 노출을 표시한다", () => {
  const e = plan([[608, 2], [6, 8]], 16);
  assert.equal(e.total, 20224);
  assert.match(e.advice, /폴더별 확인/);
  assert.doesNotMatch(e.row(0), /높음/);
  assert.match(e.row(1), /128회.*높음/);
});

test("배치의 나머지 칸은 이미지 노출에서 제외한다", () => {
  const e = plan([[101, 1]], 3, 4);
  assert.equal(e.total, 78);
  assert.match(e.totalText, /\(303\)/);
});

test("미확인 폴더, 빈 데이터와 슬라이더에 일반 기준을 적용하지 않는다", () => {
  assert.match(plan([[50, 3], [null, 2]], 20).advice, /미확인/);
  assert.doesNotMatch(plan([[0, 1]], 10).advice, /권장|NaN|Infinity/);
  assert.match(plan([[20, 2]], 10, 1, { slider: true }).advice, /슬라이더/);
});
