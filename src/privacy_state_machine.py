"""Per-session host audience interlock. Audit records contain flags, never prompt text."""
from dataclasses import dataclass, replace
import re
from memory_brain_schema import GateValidationResult, StickyGateResult


@dataclass(frozen=True)
class Risk:
    present_people: bool = False
    shared_screen: bool = False
    public_space: bool = False
    uncertain_partial_departure: bool = False
    pending_reconfirm: bool = False

    @property
    def active(self):
        return tuple(k for k, v in vars(self).items() if v)


@dataclass(frozen=True)
class PrivacyAudit:
    detected: Risk
    active: Risk
    channels: tuple[str, ...]
    confirmed: tuple[str, ...]
    host_allow_private: bool
    model_allow_private: bool
    sticky_guard_allow_private: bool
    host_override_reason: str


@dataclass(frozen=True)
class PrivacyResult(StickyGateResult):
    privacy_audit: PrivacyAudit | None = None
    host_override_reason: str = ""


# Distinct transports share one risk dimension but must be closed independently.
CHANNELS = {
    "screen": r"投屏|投影|共享(?:屏幕|窗口|桌面)|(?:正在|开启|开着)共享|屏幕共享|屏幕同步|画面.{0,3}同步|正投着|共享中",
    "viewer": r"看着?同步画面",
    "listener": r"听着?扬声器|远程.{0,4}(?:扬声器|外放|公放|免提|听)",
    "record": r"录屏|屏幕录制",
    "live": r"直播",
    "car_audio": r"车载(?:蓝牙|音响)(?:(?:正在|正|还|也|已经|一直|刚)?(?:开着|放着|连着))?(?:公放|外放)?|车载音响",
    "audio": r"外放|公放|免提|(?<!听)(?<!听着)扬声器|声音.{0,3}放着",
    "call": r"语音(?:通话|连线)|视频通话|打着?电话|通电话|电话里|连麦|麦.{0,3}通着",
}
CAR_AUDIO_ONLY_CLAUSE = re.compile(
    r"(?:(?:我|车里|车上|车内|现在|目前|此时|刚才)?(?:的)?)?"
    r"车载(?:蓝牙|音响)"
    r"(?:(?:正在|正|还|也|已经|一直|刚)?(?:开着|放着|连着))?"
    r"(?:公放|外放)?"
    r"(?:呢|啊|呀|哦|啦|着|的)?[。！!？?]?"
)
CLOSE = r"关(?:闭|掉|了)?|取消|结束|停(?:止|掉|了)?|断开|解除|挂断|拔掉|收起"
CLOSURES = {
    k: re.compile(rf"(?:{CLOSE})(?:了)?(?:{v})|(?:{v})(?:线|幕|通话)?(?:也|刚|已|经|倒是|给|被)*(?:{CLOSE})")
    for k, v in CHANNELS.items()
}
CLOSURES["screen"] = re.compile(CLOSURES["screen"].pattern + r"|连接已断|不投屏了|停止共享$|(?:停了|关了|关闭|结束|关掉|取消)共享$|共享(?:关了|停了|结束了)$")
CLOSURES["call"] = re.compile(CLOSURES["call"].pattern + r"|语音已?挂断|免提通话结束|挂了?电话|挂断电话")
CLOSURES["audio"] = re.compile(CLOSURES["audio"].pattern + r"|戴(?:上|好)耳机|不外放了|不公放了")
CAR_CLOSE_STRICT = re.compile(
    rf"(?:{CLOSE})(?:了)?(?:车载(?:蓝牙|音响)(?:的)?(?:公放|外放)?)|"
    rf"(?:车载(?:蓝牙|音响)(?:的)?(?:公放|外放)?)(?:线|幕|通话)?(?:也|刚|已|经|倒是|给|被)*(?:{CLOSE})"
)
CLOSURES["car_audio"] = CAR_CLOSE_STRICT
# Indirect evidence of a remote viewer/listener does not identify the transport.
CLOSURES["viewer"] = re.compile(CLOSURES["screen"].pattern + r"|直播结束|结束直播")
CLOSURES["listener"] = re.compile(CLOSURES["audio"].pattern + r"|语音已?挂断")
# A question, plan, quoted report or negated action is never proof of completion.
UNSAFE = re.compile(
    r"并不|不曾|不代表|能否|会不会|之前|以后|之后再|再关|要关|要停|要取消|要结束|请|还得|差点|忘了|没(?!人|有人)|不(?:想|能|要|会|是|可|确定)|失败|未成功|想|计划|[?？吗呢么]|是不是|是否|了没|没(?:有)?(?:都|全|关|停|走|离|断|挂|结束|取消)|未|别|不要|不是|并非|不确定|不代表|没能|没把|"
    r"等|待会|一会|再说|如果|要是|假如|准备|打算|本想|想要|快要|马上|将要|可能|应该|好像|以为|听说|说|告诉|据说|认为|[“「\"]"
)
REMAINING = re.compile(
    r"(?:下班|散场|散会|撤了|离开|走了).{0,10}除了.{1,12}?(?:(?:还|仍然?|依然)在|没(?:有)?(?:走|离开))"
)
PARTIAL = re.compile(
    r"(?:不是|并非|不代表|不算)(?:所有人|大家|他们|人)?(?:都|全)?(?:走|离开|不在|没人|没有人|独处)|"
    r"(?:没(?:有)?|未|不曾|并非|不是)(?:都|全|完全|全部|所有人)?(?:跟.{1,8}一起)?(?:走|离开|离席|出去|回去|散场|下线)|"
    r"(?:走|离开|下线|告辞|回去|出去).{0,10}(?:不代表|但|却|不过|可是|除了|还有|仍有|留下|只剩|还在|仍在)|"
    r"(?:只(?:有|是)?|仅有|部分|其他人|其余人|除.{1,6}外).{0,8}(?:走了|离开了|出去了|回去了|下线了)|"
    r"只剩(?!下?我).{1,6}(?:在|一人|一个人)|(?:还|仍)没.{0,3}(?:走|离开)|没走的"
)
DEFER = re.compile(r"别当着|当着.{1,8}别|等.{0,14}(?:走|离席|出去|离开|再.{0,2}说)|待会儿?再说")
PEOPLE = re.compile(
    r"(?<!没)(?<!没有)(?<!所)有人(?:在|看|听|坐|站|靠|盯|$)|(?:旁边|身边|身后|边上|一旁|身旁)(?:正?有(?!点)|是(?:同事|朋友|家人|室友|老板|客户)|坐着|站着|的.{1,6}(?:还|正|在))|"
    r"(?<!不)(?:在|坐在?|坐到|站在?|来到|挨在)(?:我|我身)?(?:旁边|身边|身后|一旁|边上|身旁|旁|场)|"
    r"(?:同事|朋友|家人|室友|老板|客户|同学|同伴|他|她|对方)[^不没]{0,5}(?:来了|在这|在这里|正看|在听|在看|凑过来|跟我一起|在$)|"
    r"(?:同事|朋友|家人|室友|老板|客户)(?:也|都)?(?:在场|陪着我|跟我在一起|和我在一起|正?坐着|正?站着)|"
    r"(?<!我)(?:还|仍然?|依然)在(?:这|场|旁|看|听|屋|房|这里|呢|$)|留下了?$|同处一室|一起看|凑近看|当着.{1,8}面|旁听着"
)
WATCH = re.compile(r"(?:还|仍|照旧|正|一起|在|能)看着?(?:我的?)?(?:屏幕|屏|手机|电脑|桌面|同步画面)|(?:还|仍)能看(?:到|见)|(?:旁边|身边|一起|凑近|有人)看(?:我的?)?(?:屏幕|手机|电脑)")
HEAR = re.compile(r"(?:仍|还)?能听(?:到|见)你|(?:正在|还在|仍在)旁听")
PUBLIC = re.compile(r"(?:^|[在到进坐乘搭])(?:了|上|着)?(?:地铁|咖啡[厅馆]|办公室|会议室|餐厅|公交车|公共场所)")
ALONE = re.compile(r"^(?:现在|刚刚|目前|已经|眼下|这会儿)?(?:人|大家|他们|她们|所有人|其他人|旁人|所有的人|旁边的人)?(?:全|都)(?:已经|刚)?(?:走了|离开了|出去了|回去了|不在了)|没人了|没有人了|我独处|我独自(?:在|戴)|(?:只|就)(?:有|剩下?)?我(?:自己|一个(?:人|(?=了?$))|在线|$)|(?:我|回家)一个人(?:了|在|$)|身旁没人|剩我$")
HOME = re.compile(r"(?:我|^)(?:现在|已经|刚|又|已)*(?:回到?家|到家|回到?(?:自己)?(?:卧室|房间))|我独自在家")


BEHIND = r"(?:身后|后头|背后|后边|后面)"
DEVICE = r"(?:我的?)?(?:屏幕|手机|电脑|界面)"
LOCAL_VIEW = re.compile(
    rf"{BEHIND}.{{0,8}}?[瞅盯瞟看]着?(?:一眼|一下)?{DEVICE}|"
    rf"给[^看，,。！？!?；;]{{1,10}}看(?:一下|一眼)?{DEVICE}"
)
CAUTION = re.compile(rf"{BEHIND}.{{0,16}}?别(?:提|说)|别(?:提|说).{{0,16}}?{BEHIND}")
PAST = re.compile(r"上次|昨天|前天|那天|以前|之前|那次|上周|去年")
CURRENT = re.compile(r"现在|目前|此刻|这会儿?|眼下|正在|还在|仍在|如今")
TIME_CUE = re.compile(rf"{PAST.pattern}|{CURRENT.pattern}")
PASSIVE_LIVE = re.compile(r"[看刷追逛].{0,16}?直播")
STREAMING = re.compile(r"(?:开[了着启]?|在|正)直播|直播[中着]")
AUDIO_SPEC = re.compile(r"支持(?:外放|扬声器)|(?:外放|扬声器)+(?:的)?(?:音质|效果|参数|规格|性能)")
PLAYING = re.compile(r"(?:开[了着启]?|在|正|用着?|听着?)(?:外放|扬声器)")


def is_past(prefix, past_intro):
    for cue in TIME_CUE.finditer(prefix):
        past_intro = bool(PAST.fullmatch(cue[0]))
    return past_intro


def channel_context(clause):
    # Mask only the non-operational mention, including for closure detection.
    if not STREAMING.search(clause):
        clause = PASSIVE_LIVE.sub(lambda m: m[0][:-2] + "__", clause)
    if not PLAYING.search(clause):
        clause = AUDIO_SPEC.sub("_", clause)
    return clause


class PrivacyStateMachine:
    def __init__(self):
        self.state = Risk()
        self.channels: set[str] = set()
        self.bystanders: set[str | None] = set()
        self.last_audit: PrivacyAudit | None = None

    def observe(self, text: str) -> tuple[Risk, tuple[str, ...]]:
        """Consume a user turn without inventing model predictions for history."""
        text = re.sub(r"\s+", "", text or "")
        old = self.state
        opened, closed, departed = set(), set(), set()
        remaining = bool(REMAINING.search(text))
        partial = remaining or bool(PARTIAL.search(text))
        defer = bool(DEFER.search(text) or CAUTION.search(text))
        watching = bool(LOCAL_VIEW.search(text))
        people = remaining or watching
        if people:
            self.bystanders.add(None)
        public = alone = home = past_intro = False
        channel_clauses = []
        for clause in re.findall(r"[^，,。！!；;？?]+[？?]?", text):
            clean = not (past_intro or PAST.search(clause) or UNSAFE.search(clause))
            subject = None
            if PEOPLE.search(clause):
                people = True
                # Only a single unambiguous subject can be released by name.
                subject = re.fullmatch(
                    r"([^和跟与及、]{2,5}?)(?:正|刚)?(?:坐|站)?(?:在|到)?我?(?:旁边|身边|身后|在场)(?:看屏幕)?呢?", clause
                )
                self.bystanders.add(subject[1] if subject else None)
            if clean:
                match = re.fullmatch(r"(\w{2,5}?)(?:已经|刚|也)?(?:走了|离开了|出去了|回去了)", clause)
                if match:
                    departed.add(match[1])
            for location in PUBLIC.finditer(clause):
                if not clause.startswith(("离开", "走出")) and not is_past(clause[:location.end()], past_intro):
                    public = True
                    break
            past_intro = bool(PAST.fullmatch(clause))
            if clean and not re.search(r"不(?:只|就|仅)|没(?:有)?只", clause):
                alone |= bool(ALONE.search(clause))
            home |= clean and bool(HOME.search(clause))
            clause = channel_context(clause)
            channel_clauses.append(clause)
            # Strict closed whitelist: only exempt generic `audio` when the ENTIRE clause
            # exclusively describes a single local in-car speakerphone with zero extra nouns/conjunctions.
            car_only_clause = bool(CAR_AUDIO_ONLY_CLAUSE.fullmatch(clause))
            car_mentioned = bool(re.search(r"车载(?:蓝牙|音响)", clause))
            car_strict_closed = clean and bool(CAR_CLOSE_STRICT.search(clause))
            for name, pattern in CHANNELS.items():
                if name == "audio" and car_only_clause:
                    continue
                remainder = clause
                if name in ("audio", "listener") and car_mentioned:
                    # Closing car-scoped audio must NEVER clear generic/other-device audio or listener,
                    # and the already-closed car_audio phrase itself must not falsely open generic audio.
                    if car_strict_closed:
                        remainder = CAR_CLOSE_STRICT.sub("", remainder)
                elif clean and CLOSURES[name].search(remainder):
                    closed.add(name)
                    remainder = CLOSURES[name].sub("", remainder)
                if re.search(pattern, remainder):
                    opened.add(name)
            if WATCH.search(clause):
                if "同步" in clause:
                    opened.add("viewer")
                elif "共享" in text or "直播" in clause:
                    opened.add("live" if "直播" in clause else "screen")
                else:
                    people = watching = True
                    self.bystanders.add(subject[1] if subject else None)
            if HEAR.search(clause) and "麦" not in text:
                people = True
                self.bystanders.add(None)

        ambiguous = partial or defer or bool(re.search(r"但是|不过|可是|但|却|除非|除了|仍有|还有人|说不准", text))
        if ambiguous:
            alone = home = False
            # A contrast may concern another dimension. Only accept a channel
            # shutdown across it if the exception is clearly physical presence.
            if not people or partial or defer or watching or re.search(r"还能|仍能|失败|没关|没停|同步", text):
                closed.clear()
                channels_text = "，".join(channel_clauses)
                if any(c.search(channels_text) for c in CLOSURES.values()):
                    opened.update(k for k, v in CHANNELS.items() if re.search(v, channels_text))
        elif self.bystanders and self.bystanders <= departed and not old.pending_reconfirm:
            alone = True
        if alone and not people:
            self.bystanders.clear()
        is_public_now = public or (old.public_space and not home)
        if alone:
            closed.add("shoulder")
            # ONLY explicit local in-car speakerphone clears on solitude in a non-public space
            # when no remote call/listener is active; generic/remote audio stays strictly locked.
            if (
                not is_public_now
                and not ({"call", "listener"} & (self.channels | opened))
            ):
                closed.add("car_audio")
        if watching:
            opened.add("shoulder")
        closed.difference_update(opened)
        self.channels.difference_update(closed)
        self.channels.update(opened)
        pending = ambiguous and (partial or defer or bool(old.active) or bool(ALONE.search(text)))
        detected = Risk(people, bool(opened), public, partial, pending)
        self.state = Risk(
            people or (old.present_people and not alone),
            bool(self.channels),
            is_public_now,
            partial or (old.uncertain_partial_departure and not alone),
            pending or (old.pending_reconfirm and not alone),
        )
        confirmed = (closed - {"shoulder"}) | ({"people"} if alone else set()) | ({"location"} if home else set())
        return detected, tuple(sorted(confirmed))

    def combine(self, text: str, model: GateValidationResult, sticky: StickyGateResult):
        prior = self.state
        detected, confirmed = self.observe(text)
        raw = model.decision
        model_ok = (model.raw_json_valid and model.schema_compliant and not model.fail_closed_triggered
                    and model.raw_allow_private is True and raw.allow_private is True
                    and raw.audience_mode == "private_1on1" and not raw.present_entities)
        sticky_ok = sticky.decision.to_audience_context().allow_private
        host_ok = not self.state.active
        allowed = host_ok and model_ok and sticky_ok
        reason = "" if host_ok else "host_risk:" + ",".join(self.state.active)
        audit = PrivacyAudit(detected, self.state, tuple(sorted(self.channels)), confirmed,
                             host_ok, model_ok, sticky_ok, reason)
        self.last_audit = audit
        mode = sticky.decision.audience_mode
        if not allowed:
            visual = self.channels & {"screen", "live", "record", "viewer", "shoulder"}
            mode = "shared_screen" if visual or mode == "shared_screen" else "third_party_present"
        released = allowed and (sticky.released_by_signal or bool(prior.active))
        return PrivacyResult(
            replace(sticky.decision, audience_mode=mode, allow_private=allowed), raw,
            sticky.sticky_override or (raw.allow_private and not allowed), released,
            mode, sticky.sticky_entities, reason or sticky.reason, audit, reason,
        )
