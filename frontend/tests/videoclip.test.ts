import assert from "node:assert/strict";
import { mock, test } from "node:test";
import { ClipRecorder, SEG_MS } from "../src/monitor/videoclip.ts";

/** MediaRecorder giả: như trình duyệt, `dataavailable` tới bất đồng bộ SAU khi stop() trả về. */
class FakeRecorder {
  static isTypeSupported = () => true;
  state = "inactive";
  ondataavailable: ((e: { data: { size: number } }) => void) | null = null;
  start() { this.state = "recording"; }
  stop() { this.state = "inactive"; queueMicrotask(() => this.ondataavailable?.({ data: { size: 1 } })); }
}

test("mốc thời gian của đoạn video là lúc BẮT ĐẦU đoạn đó", async () => {
  const g = globalThis as any;
  g.window = globalThis;
  g.MediaRecorder = FakeRecorder;
  g.MediaStream = class {};
  mock.timers.enable({ apis: ["setTimeout"] });
  let now = 0;
  const sent: { t: number; part: number }[] = [];
  const rec = new ClipRecorder({ getVideoTracks: () => [{}] } as any, () => now, (seg, _why, _cid, part) => sent.push({ t: seg.t, part }));
  assert.ok(rec.start());
  const step = async () => { now += SEG_MS / 1000; mock.timers.tick(SEG_MS); await Promise.resolve(); await Promise.resolve(); };
  await step(); await step(); await step();      // đã ghi xong các đoạn 0, 5, 10; đang ghi đoạn 15
  rec.capture("no_face", "c1");
  await step(); await step(); await step();
  rec.stop();
  mock.timers.reset();
  assert.deepEqual(sent, [{ t: 5, part: 0 }, { t: 10, part: 1 }, { t: 15, part: 2 }, { t: 20, part: 3 }]);
});
