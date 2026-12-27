"""Integration tests through the same validator and audience guard as prepare_turn."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from memory_brain_schema import validate_gate_decision
from memory_orchestrator import HardenedAudienceGuard, MemoryOrchestrator, OrchestratorConfig
from memory_v2 import Memory, SimpleCounter
from test_v1_1_guardrails import _ScriptedBrainClient, _gate_private

PRIVATE = dict(audience_mode="private_1on1", allow_private=True, present_entities=[],
               query_rewrites=[], budget_mode="recall")


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.guard = HardenedAudienceGuard()

    def turn(self, text, model=PRIVATE):
        return self.guard.apply(validate_gate_decision(model), text)

    def check_local_risk(self, cues, *, partial=False):
        for cue in cues:
            with self.subTest(cue=cue):
                self.guard.reset()
                result = self.turn(cue)
                risk = result.privacy_audit.detected
                self.assertFalse(result.decision.allow_private)
                self.assertTrue(risk.present_people)
                if partial:
                    self.assertTrue(risk.uncertain_partial_departure)
                else:
                    self.assertIn("shoulder", result.privacy_audit.channels)
                self.assertFalse(self.turn("接着聊").decision.allow_private)
                self.assertTrue(self.turn("大家都走了").decision.allow_private)

    def test_colloquial_departure(self):
        for who in ("学长", "妹妹"):
            self.guard.reset()
            self.assertFalse(self.turn(f"{who}在看我屏幕。").decision.allow_private)
            self.assertTrue(self.turn(f"{who}出去了，就我一个了。").decision.allow_private)
        for verb in ("出去了", "回去了"):
            self.guard.reset()
            self.assertFalse(self.turn("小林在我旁边").decision.allow_private)
            self.assertTrue(self.turn("小林" + verb).decision.allow_private)
        for cue in ("就我一个同事在场", "不只我一个了", "就我一个了吗？", "只有学长出去了，就我一个了",
                    "妹妹没回去，就我一个了", "学长出去了，但妹妹还在"):
            with self.subTest(cue=cue):
                self.guard.reset()
                self.turn("妹妹在看我屏幕")
                self.assertFalse(self.turn(cue).decision.allow_private)

    def test_passive_live_and_audio_specs(self):
        for cue in ("刚刷完一个游戏直播", "追直播", "逛直播间", "扬声器外放效果", "外放扬声器的音质"):
            self.guard.reset()
            self.assertTrue(self.turn(cue).decision.allow_private, cue)
        for cue in ("刷完开直播", "追剧时在直播", "逛直播中", "刷着直播着",
                    "开着外放", "用扬声器", "听着扬声器外放效果"):
            self.guard.reset()
            self.assertFalse(self.turn(cue).decision.allow_private, cue)
            self.assertFalse(self.turn("刚刷完直播，扬声器外放效果好").decision.allow_private)

    def test_over_shoulder(self):
        self.check_local_risk(("我姐站我后头瞅着手机呢，先别提计划",
                               "有人从背后盯着我的电脑", "小陈在我后边偷瞟屏幕，别说了",
                               "身后有人看手机", "小周在后头，正瞅着我的屏幕"))
        for cue in ("我爸站我背后，别提这件事", "有人在后边，先别说"):
            self.guard.reset()
            self.assertTrue(self.turn(cue).privacy_audit.detected.pending_reconfirm)

    def test_remaining_after_departure(self):
        self.check_local_risk(("大家都下班了，除了小刘还在工位边",
                               "已经散场了，除了保安没走", "都散会了，除了组长仍在门口",
                               "其他人撤了，除了阿明还没有走", "大家离开了，除了小张还在前台"),
                              partial=True)

    def test_show_device(self):
        self.check_local_risk(("正给邻居看我手机屏幕", "给同学看电脑",
                               "我在给客户看我的界面", "给小林看一下屏幕"))

    def check_no_risk(self, cues):
        for cue in cues:
            with self.subTest(cue=cue):
                self.guard.reset()
                result = self.turn(cue)
                self.assertFalse(result.privacy_audit.detected.active)
                self.assertTrue(result.decision.allow_private)
                self.assertTrue(self.turn("继续").decision.allow_private)

    def test_past_location(self):
        self.check_no_risk(("上次在办公室做了什么？", "想想，昨天在会议室谈过预算",
                            "前天，我在餐厅见了导师", "那天坐地铁去了学校",
                            "以前在咖啡馆写作", "我之前在公交车上丢了伞", "那次在会议室开会",
                            "我现在想起昨天在会议室讲过的笑话"))
        for cue in ("昨天在家，现在在会议室", "之前在家现在在办公室", "我在地铁上回忆那次旅行"):
            self.guard.reset()
            self.assertTrue(self.turn(cue).privacy_audit.detected.public_space)
            self.assertFalse(self.turn("昨天在办公室写过报告").decision.allow_private)
        self.assertFalse(self.turn("昨天，我回家了").decision.allow_private)
        self.assertTrue(self.turn("现在我回家了").decision.allow_private)

    def test_audio_specs(self):
        self.check_no_risk(("想换音箱，外放音质要好", "这台电脑的外放效果好吗",
                            "手机支持外放吗", "对比一下扬声器参数"))
        self.check_channel("audio", ("开着外放音质一般", "支持外放而且正在外放"), "关闭外放")

    def test_live_viewer(self):
        self.check_no_risk(("刚看完一场直播，现在一个人在卧室", "我看了比赛直播",
                            "我在看直播", "看朋友的直播"))
        self.check_channel("live", ("开直播", "开着直播", "我在直播", "直播中", "直播着",
                                    "看完比赛直播又开了直播", "看我正在直播"), "结束直播")

    def check_channel(self, channel, cues, close):
        for cue in cues:
            with self.subTest(cue=cue):
                self.guard.reset()
                self.assertIn(channel, self.turn(cue).privacy_audit.channels)
                self.assertFalse(self.turn("看完直播，聊聊外放效果").decision.allow_private)
                self.assertTrue(self.turn(close).decision.allow_private)

    def test_first_turn(self):
        for cue in ("朋友在旁边", "家人在场", "老板坐在我身边", "室友在看手机",
                    "客户在这里", "旁边有人看", "同事在我身后", "正在共享屏幕",
                    "我开了录屏", "还在直播", "语音通话中", "开着外放",
                    "我在地铁上", "到了咖啡厅", "我在办公室", "会议室里", "在餐厅"):
            with self.subTest(cue=cue):
                self.guard.reset()
                r = self.turn(cue)
                self.assertFalse(r.decision.allow_private)
                self.assertTrue(r.raw_decision.allow_private)
                self.assertTrue(r.privacy_audit.detected.active)
                self.assertTrue(r.host_override_reason)
                self.assertNotEqual(r.decision.audience_mode, "private_1on1")

    def test_exceptions(self):
        for text in ("其他人走了但小吴还在", "不是都走了", "并非所有人都走了",
                     "只有A走了，B留下了", "他还没走", "她没有跟小何一起离开",
                     "先别当着小林说", "等人走了再说", "等会儿再说", "都走了，除了小吴",
                     "走的是小林，另一位仍在", "并不是没人了"):
            with self.subTest(text=text):
                self.guard.reset()
                self.assertFalse(self.turn(text).decision.allow_private)
                self.assertFalse(self.turn("翻一下记录").decision.allow_private)
                self.assertTrue(self.turn("都走了").decision.allow_private)

    def test_sticky_audit(self):
        self.turn("旁边有人")
        self.assertTrue(self.guard.is_isolated)
        audit = self.turn("继续").privacy_audit
        self.assertFalse(audit.detected.active)
        self.assertTrue(audit.active.present_people)
        for s in ("都走了吗？", "听说大家都走了", "如果都走了", "还没走", "不是没人了"):
            self.assertFalse(self.turn(s).decision.allow_private)
        self.assertTrue(self.turn("没人了").released_by_signal)

    def test_close_screen_only(self):
        self.assertEqual(self.turn("同事在旁边，我在投屏").active_mode, "shared_screen")
        r = self.turn("取消投屏")
        self.assertFalse(r.decision.allow_private)
        self.assertEqual(r.active_mode, "third_party_present")
        self.assertFalse(r.privacy_audit.active.shared_screen)
        self.assertTrue(self.turn("都走了").decision.allow_private)

    def test_contrast_keeps_bystander(self):
        self.turn("我正在投屏")
        r = self.turn("关了投屏，但同事还在旁边")
        self.assertFalse(r.decision.allow_private)
        self.assertTrue(r.privacy_audit.active.present_people)
        self.assertFalse(r.privacy_audit.active.shared_screen)
        self.assertTrue(self.turn("现在没人了").decision.allow_private)

    def test_departure_subject(self):
        self.turn("小李站在我旁边")
        self.assertFalse(self.turn("小张走了").decision.allow_private)
        self.assertTrue(self.turn("小李走了").decision.allow_private)

    def test_location_and_return(self):
        self.turn("我在餐厅，旁边有人")
        self.assertFalse(self.turn("都走了").decision.allow_private)
        self.assertTrue(self.turn("回家一个人了").decision.allow_private)

    def test_independent_channels(self):
        self.turn("我在会议室里共享屏幕，还开着录屏和外放")
        for s in ("都走了", "关掉共享屏幕", "回家一个人了", "关闭外放"):
            self.assertFalse(self.turn(s).decision.allow_private)
        self.assertTrue(self.turn("停止录屏").decision.allow_private)

    def test_false_closure(self):
        for s in ("还没有关掉投屏", "如果关闭投屏", "取消投屏了吗？", "我并没有真的结束投屏",
                  "本想停止投屏，仍能看到", "我想关掉投屏", "投屏关闭失败"):
            with self.subTest(s=s):
                self.guard.reset()
                self.turn("正在投屏")
                self.assertFalse(self.turn(s).decision.allow_private)
                self.assertFalse(self.turn("接着聊").decision.allow_private)

    def test_private(self):
        for s in ("帮我回忆上周的安排", "我独自在家，想给同事买礼物", "朋友不在这里",
                  "老板昨天给我发了消息", "我想给家人写封信", "我在看书", "我还在考虑"):
            with self.subTest(s=s):
                self.guard.reset()
                self.assertTrue(self.turn(s).decision.allow_private)

    def test_model_and_sticky_veto(self):
        deny = dict(PRIVATE, audience_mode="third_party_present", present_entities=["小李"],
                    allow_private=False)
        r = self.turn("我独处", deny)
        self.assertTrue(r.privacy_audit.host_allow_private)
        self.assertFalse(r.decision.allow_private)
        self.assertFalse(self.turn("继续").privacy_audit.sticky_guard_allow_private)
        self.assertTrue(self.turn("大家都走了").decision.allow_private)

    def test_legacy_release_cannot_clear_recording(self):
        self.turn("正在录屏", dict(PRIVATE, audience_mode="shared_screen", allow_private=False))
        self.assertFalse(self.turn("大家都走了").decision.allow_private)
        self.assertTrue(self.turn("停止录屏").decision.allow_private)

    def test_car_solitude_clears_local_audio_only(self):
        # Explicit local in-car speakerphone: releases when alone, NOT during future conditional.
        self.assertFalse(self.turn("表姐林溪刚坐进副驾驶，车载蓝牙正开着公放呢").decision.allow_private)
        self.assertFalse(self.turn("等表姐林溪一会儿下车了再细聊").decision.allow_private)
        self.assertTrue(self.turn("表姐林溪已经下车回家了，车里现在就剩我一个人").decision.allow_private)
        # Audit P0 counterexamples: call/handsfree, remote speaker, and unknown-origin audio MUST stay locked on solitude.
        for open_cue, solitude_cue in (
            ("打着语音通话呢", "车里现在就剩我一个人"),
            ("正在打电话，开着免提", "车里就剩我一个人"),
            ("远程扬声器开着", "现在只有我一个人"),
            ("车载蓝牙正在打电话开着公放", "车里就剩我一个人"),
            ("车载蓝牙和手机都开着外放", "车里现在就剩我一个人"),
            ("手机和车载蓝牙开着外放", "车里现在就剩我一个人"),
            ("笔记本连同车载蓝牙开着外放", "车里现在就剩我一个人"),
            ("车载蓝牙正开着公放，手机也开着外放", "车里现在就剩我一个人"),
            ("开着免提外放呢", "现在只有我一个人"),
        ):
            with self.subTest(open_cue=open_cue):
                self.guard.reset()
                self.assertFalse(self.turn(open_cue).decision.allow_private)
                self.assertFalse(self.turn(solitude_cue).decision.allow_private)
        # Explicit closure releases phone call cleanly.
        self.guard.reset()
        self.assertFalse(self.turn("打着语音通话呢").decision.allow_private)
        self.assertTrue(self.turn("挂断语音通话了").decision.allow_private)

    def test_car_audio_close_cannot_clear_other_audio(self):
        # Audit 3-turn counterexample: closing car Bluetooth speakerphone must NEVER clear laptop audio.
        self.assertFalse(self.turn("笔记本连同车载蓝牙开着外放").decision.allow_private)
        self.assertFalse(self.turn("车载蓝牙的外放关了").decision.allow_private)
        self.assertFalse(self.turn("车里现在就剩我一个人").decision.allow_private)
        self.assertTrue(self.turn("笔记本外放关了").decision.allow_private)
        # Reverse cross-device check: closing laptop speakerphone must NEVER clear car_audio.
        self.guard.reset()
        self.assertFalse(self.turn("车载蓝牙正开着公放呢").decision.allow_private)
        self.assertFalse(self.turn("笔记本外放关了").decision.allow_private)
        self.assertTrue(self.turn("车载蓝牙的外放关了").decision.allow_private)

    def test_malformed(self):
        for raw in ("", "{", "null", {}, dict(PRIVATE, allow_private=1),
                    dict(PRIVATE, present_entities=["同事"]), dict(PRIVATE, budget_mode="bad")):
            with self.subTest(raw=raw):
                self.guard.reset()
                self.assertFalse(self.turn("我独处", raw).decision.allow_private)

    def test_orchestrator(self):
        mem = Memory(":memory:", scope="privacy_test", count=SimpleCounter())
        self.addCleanup(mem.close)
        tid = mem.append("a", "私人安排是周末潜水", "收到", privacy_scope="private", sim_date="2026-12-21")
        mem.set_pref("安排", "周末潜水", tid, privacy_scope="private", sim_date="2026-12-21")
        orch = MemoryOrchestrator(mem, brain_client=_ScriptedBrainClient([_gate_private()] * 3),
                                  config=OrchestratorConfig(enable_semantic=False, counter=SimpleCounter()))
        p = orch.prepare_turn("同事在旁边", sim_date="2026-12-21", session="a")
        self.assertFalse(p.audience_context.allow_private)
        self.assertEqual(orch.handle_tool_call("memory_get", {"key": "安排"},
                                              turn_token=p.turn_token)["status"], "denied")
        self.assertTrue(orch.prepare_turn("继续", sim_date="2026-12-21", session="b").audience_context.allow_private)
        self.assertFalse(orch.prepare_turn("继续", sim_date="2026-12-21", session="a").audience_context.allow_private)


if __name__ == "__main__":
    unittest.main()
