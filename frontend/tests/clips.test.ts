import assert from "node:assert/strict";
import { test } from "node:test";
import { ClipPlanner, type SegmentInfo } from "../src/monitor/clips.ts";

// đoạn 4 giây liên tiếp: id k phủ [4(k-1), 4k)
const seg = (k: number): SegmentInfo => ({ id: k, t0: 4 * (k - 1), t1: 4 * k });
const ids = (items: { seg: SegmentInfo }[]) => items.map((x) => x.seg.id);

test("sự kiện gửi ngay các đoạn 10 giây trước đó đang giữ trong vòng, rồi các đoạn tới hết 10 giây sau", () => {
  const p = new ClipPlanner<SegmentInfo>(10, 10, 4, 40, 15);
  for (let k = 1; k <= 8; k++) assert.deepEqual(p.addSegment(seg(k)), []);  // 32 giây đầu: không gửi gì
  const now = 32;
  assert.deepEqual(ids(p.trigger(now, "head_away")), [6, 7, 8]);            // [20,32) giao [22,32)
  assert.deepEqual(ids(p.addSegment(seg(9))), [9]);                          // [32,36)
  assert.deepEqual(ids(p.addSegment(seg(10))), [10]);                        // [36,40)
  assert.deepEqual(ids(p.addSegment(seg(11))), [11]);                        // [40,44) còn giao tới 42
  assert.deepEqual(p.addSegment(seg(12)), []);                               // [44,48) qua hết: clip đóng
  assert.equal(p.active, false);
});

test("các đoạn của một clip cùng mã clip, đánh số thứ tự", () => {
  const p = new ClipPlanner<SegmentInfo>(10, 10, 4, 40, 15);
  for (let k = 1; k <= 3; k++) p.addSegment(seg(k));
  const first = p.trigger(12, "speech");
  const next = p.addSegment(seg(4));
  const all = [...first, ...next];
  assert.equal(new Set(all.map((x) => x.clipId)).size, 1);
  assert.deepEqual(all.map((x) => x.seq), [0, 1, 2, 3]);
  assert.ok(all.every((x) => x.why === "speech"));
});

test("sự kiện dồn dập gộp thành một clip nhưng không dài quá 40 giây", () => {
  const p = new ClipPlanner<SegmentInfo>(10, 10, 4, 40, 15);
  p.trigger(10, "head_away");                      // clip [0, 20)
  let sent: number[] = [];
  for (let k = 1; k <= 13; k++) {                  // tới giây 52: vẫn trong khoảng nghỉ sau khi clip đóng ở 40
    sent = sent.concat(ids(p.addSegment(seg(k))), ids(p.trigger(4 * k, "head_away")));  // còn quay đi mỗi đoạn
  }
  assert.deepEqual(sent, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);  // đoạn [0,40) — không gửi thêm sau 40 giây
  // vẫn quay đi sau khoảng nghỉ (40 + 15) -> clip thứ hai, có đoạn trước đó trong vòng
  p.addSegment(seg(14));
  const second = p.trigger(56, "head_away");
  assert.deepEqual(ids(second), [12, 13, 14]);
  assert.notEqual(second[0].clipId, undefined);
});

test("nghỉ 15 giây giữa hai clip, và không gửi lại đoạn đã gửi", () => {
  const p = new ClipPlanner<SegmentInfo>(10, 10, 4, 40, 15);
  for (let k = 1; k <= 3; k++) p.addSegment(seg(k));
  assert.deepEqual(ids(p.trigger(12, "no_face")), [1, 2, 3]);   // [2,22)
  for (let k = 4; k <= 6; k++) p.addSegment(seg(k));            // gửi 4, 5; đoạn 6 [20,24) giao tới 22 -> gửi
  assert.equal(p.addSegment(seg(7)).length, 0);                  // [24,28): clip đóng ở 22
  assert.deepEqual(p.trigger(30, "no_face"), []);                // 30 < 22 + 15: còn trong khoảng nghỉ
  for (let k = 8; k <= 10; k++) p.addSegment(seg(k));
  assert.deepEqual(ids(p.trigger(40, "no_face")), [8, 9, 10]);   // đoạn 7 [24,28) không giao [30,40); 6 đã gửi
});

test("vòng chỉ giữ ~18 giây: đoạn quá cũ không còn để gửi", () => {
  const p = new ClipPlanner<SegmentInfo>(10, 10, 4, 40, 15);
  for (let k = 1; k <= 30; k++) p.addSegment(seg(k));            // 120 giây
  const got = ids(p.trigger(120, "multi_face"));
  assert.deepEqual(got, [28, 29, 30]);
});
