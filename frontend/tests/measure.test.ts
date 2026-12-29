import assert from "node:assert/strict";
import { test } from "node:test";
import { CLEAN, ratePerSecond, summarize } from "../src/pages/test/measure.ts";

test("tỉ lệ phát hiện theo đúng ngưỡng luật, và liệt kê báo nhầm lớp khác", () => {
  const r = summarize("obj_phone", [
    { obj_phone: 0.5, obj_book: 0.9 }, { obj_phone: 0.3 }, { obj_phone: 0.1 }, {},
  ]);
  assert.deepEqual([r.frames, r.hit, r.hitLow, r.max], [4, 0.25, 0.5, 0.5]);
  assert.deepEqual(r.others, [{ key: "obj_book", rate: 0.25 }]);
});

test("tình huống sạch chỉ đếm báo nhầm; không có khung thì không chia cho 0", () => {
  const r = summarize(CLEAN, [{ obj_phone: 0.6 }, { obj_phone: 0.2 }]);
  assert.equal(r.hit, 0);
  assert.deepEqual(r.others, [{ key: "obj_phone", rate: 0.5 }]);
  assert.equal(summarize("obj_phone", []).hit, 0);
});

test("fps bỏ mốc cũ", () => {
  assert.equal(ratePerSecond([0, 5000, 5100, 5200], 5200), 10);
  assert.equal(ratePerSecond([5000], 5000), 0);
});
