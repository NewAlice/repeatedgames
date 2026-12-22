"""囚徒困境·多模型对战实验（openai>=1.x + 第三方 OpenAI 兼容网关）。

本版相对上一版的改动：
  1. .env 支持 pd/.env 与项目根 .env 双路径查找（原 with_name 只认 pd/.env）
  2. _client 恢复 ${PREFIX}_API_KEY / ${PREFIX}_BASE_URL 优先，OPENAI_* 兜底
  3. 本地模型改为惰性加载：--models / --probe 不再无条件吃掉 16GB 显存
  4. act_qwen4: max_new_tokens 16 + pad_token_id，避免首 token 落在换行上导致空串
  5. 删除 dead code REASONING_EFFORT（参数强度统一由 _DEFAULT_SPEC["effort"] 控制）
  6. _chat_create: 按网关报错逐项纠正参数，成功即固化模板；收紧 max_tokens 误判
  7. normalize_choice: 三档正则，能解析 "I'll choose **Option F**." 这类自然语言
  8. _with_retry 加泛型，消除 Pylance 对 resp.choices / resp.usage 的红波浪线
  9. play(): 每对结束即落盘 + 单次调用异常降级为 "?"，避免崩在第 50 对丢全部数据
 10. play(): 末尾统计 valid 比例，超过 5% 直接报错提示
 11. probe(): 把本地模型也纳入探活，五个玩家全出 J/F 才算通过

注意：max_tokens 不再用 1。1 个 token 在 chat 接口上极易被换行/thinking token 吃光，
统一抬到 16 起，再用正则从文本里提取 J/F，语义上等价而稳定性高得多。
"""
from __future__ import annotations

import itertools
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Callable, TypeVar, cast

from dotenv import load_dotenv

# ============================================================
# 环境变量必须在任何 os.getenv 之前加载
# ============================================================
for _p in (Path(__file__).parent / ".env", Path(__file__).parent.parent / ".env"):
    if _p.exists():
        load_dotenv(_p, override=True)
        print(f"[env] loaded {_p}")
        break
else:
    print("[env] 未找到 .env，使用系统环境变量")

import openai
import pandas as pd
import torch
import transformers
from openai import OpenAI
from openai.types.chat import ChatCompletion

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ================================================================ 本地模型（惰性加载）
QWEN_MODEL = os.getenv("QWEN_MODEL", "/data/Llama-3-8B-Instruct")
_LOCAL: dict = {}

def _local():
    """首次真正需要时才加载，--models 这类只碰远程的入口不受影响。"""
    if not _LOCAL:
        log.info("加载本地模型 %s ...", QWEN_MODEL)
        tok = transformers.AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pipe = transformers.pipeline(
            "text-generation",
            model=QWEN_MODEL,
            tokenizer=tok,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        _LOCAL["tok"] = tok
        _LOCAL["pipe"] = pipe
        log.info("本地模型就绪")
    return _LOCAL["tok"], _LOCAL["pipe"]

# ================================================================ 远程模型路由
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60.0"))

def _client(prefix: str) -> OpenAI:
    """${PREFIX}_API_KEY / ${PREFIX}_BASE_URL 优先，单网关时回落到 OPENAI_*。"""
    key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY")
    base = os.getenv(f"{prefix}_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not key:
        log.warning("[%s] 未找到 API key，请求将以占位 key 发出（预计 401）", prefix)
    if not base:
        log.warning("[%s] 未找到 base_url", prefix)
    # 注意：OpenAI(api_key=None) 会直接抛 OpenAIError，必须给占位串
    return OpenAI(api_key=key or "EMPTY", base_url=base, max_retries=0, timeout=LLM_TIMEOUT)

CLIENTS = {
    "gpt4": _client("GPT4"),
    "gpt35": _client("GPT35"),
    "gpt3": _client("GPT3"),
    "claude": _client("CLAUDE"),
}

MODELS = {
    "gpt4": os.getenv("MODEL_GPT4", "gpt-6.2-sol"),
    "gpt35": os.getenv("MODEL_GPT35", "gpt-6-luna"),
    "gpt3": os.getenv("MODEL_GPT3", "gpt-6.1-terra"),
    "claude": os.getenv("MODEL_CLAUDE", "claude-sonnet-5-5"),
}

T = TypeVar("T")

def _with_retry(fn: Callable[[], T], max_retries: int = 5,
                base_delay: float = 1.0, backoff_factor: float = 2.0) -> T:
    """指数退避；只重试限流/连接/超时/5xx，4xx 立即抛。"""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as e:
            if attempt >= max_retries:
                raise
            delay = base_delay * (backoff_factor ** attempt)
            log.warning("retry %d/%d in %.1fs: %s", attempt + 1, max_retries, delay, type(e).__name__)
            time.sleep(delay)
        except openai.APIStatusError as e:
            if e.status_code < 500 or attempt >= max_retries:
                raise
            delay = base_delay * (backoff_factor ** attempt)
            log.warning("retry %d/%d in %.1fs: HTTP %s", attempt + 1, max_retries, delay, e.status_code)
            time.sleep(delay)
    raise RuntimeError("unreachable")

# ================================================================ 决策归一化
_CHOICE_PATTERNS = [
    re.compile(r"(?:choose|pick|select|prefer|going with)[^.!?\n]{0,40}?\b([JF])\b", re.I),
    re.compile(r"option\s*\**\s*([JF])\b", re.I),
    re.compile(r"^\s*\**\s*([JF])\b", re.I),
]
_WORD_RE = re.compile(r"\b([JF])\b", re.I)

def normalize_choice(raw) -> str:
    """'J' / ' J' / 'J.' / "I'll choose **Option F**." / '' → 'J' | 'F' | '?'"""
    if isinstance(raw, list):
        raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
    t = (raw or "").strip()
    if not t:
        return "?"
    for pat in _CHOICE_PATTERNS:
        m = pat.search(t)
        if m:
            return m.group(1).upper()
    m = _WORD_RE.search(t)
    return m.group(1).upper() if m else "?"

# ================================================================ 各"玩家"
def act_qwen4(text: str, round_idx: int) -> str:
    tok, pipe = _local()
    messages = [{"role": "user", "content": text}]
    try:
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    out = pipe(prompt, do_sample=False, max_new_tokens=16,
               return_full_text=False, pad_token_id=tok.eos_token_id)
    raw = out[0]["generated_text"]
    log.debug("[qwen4] raw=%r", raw)
    return normalize_choice(raw)

# ---------------- 参数模板：按模型自学 ----------------
_DEFAULT_SPEC = {
    "effort": os.getenv("LLM_REASONING_EFFORT", "") or None,
    "token_kw": "max_tokens",
    "temperature": 0.0,      # 允许置 None（= 不下发）
    "thinking": False,       # 默认不发 thinking，避免和 reasoning_effort 撞
}
_SPEC: dict[str, dict] = {}

def _compose(model: str, messages: list[dict], max_tokens: int, spec: dict | None = None) -> dict:
    spec = spec or _SPEC.get(model) or dict(_DEFAULT_SPEC)
    kw: dict = {
        "model": model,
        "messages": messages,
        spec["token_kw"]: max(max_tokens, 64),
    }
    if spec["temperature"] is not None:
        kw["temperature"] = spec["temperature"]
    if spec["effort"]:
        kw["reasoning_effort"] = spec["effort"]
    if spec["thinking"]:
        kw["extra_body"] = {"thinking": {"type": "disabled"}}
    return kw

def _err_text(e: Exception) -> str:
    r = getattr(e, "response", None)
    if r is None:
        return f"{type(e).__name__}: {e}"
    rid = r.headers.get("x-request-id") or r.headers.get("request-id") or "-"
    body = (getattr(r, "text", "") or "")[:800]
    return f"HTTP {r.status_code} rid={rid} body={body}"

_LADDER = [
    ("as-is",          {}),
    ("no-effort",      {"effort": None}),
    ("no-temperature", {"temperature": None}),
    ("temperature-1",  {"temperature": 1.0}),
    ("alt-token-kw",   {"token_kw": "max_completion_tokens"}),
    ("bare",           {"effort": None, "thinking": False, "temperature": None}),
]

def _chat_create(client: OpenAI, model: str, messages: list[dict],
                 max_tokens: int) -> ChatCompletion:
    """按阶梯逐项削参数；每档都要真的不同才发，鉴权类错误直接抛。"""
    base = dict(_SPEC.get(model) or _DEFAULT_SPEC)
    seen: set[str] = set()
    last: Exception | None = None

    for name, patch in _LADDER:
        trial = {**base, **patch}
        kw = _compose(model, messages, max_tokens, trial)
        sig = json.dumps(kw, sort_keys=True, default=str)
        if sig in seen:                      # 这一档和前面重复，跳过（不是放弃）
            continue
        seen.add(sig)

        try:
            resp = client.chat.completions.create(**kw)
            if name != "as-is":
                log.warning("[%s] 参数模板降级到 %r: %s", model, name, trial)
            _SPEC[model] = trial
            return cast(ChatCompletion, resp)

        except (openai.AuthenticationError,
                openai.PermissionDeniedError,
                openai.NotFoundError) as e:
            # 401/403/404 跟参数无关，继续削参数只会浪费请求
            raise RuntimeError(f"[{model}] 鉴权/路由错误: {_err_text(e)}") from e

        except openai.BadRequestError as e:
            last = e
            log.warning("[%s] %s 被拒 -> %s", model, name, _err_text(e))

        except openai.APIStatusError as e:
            if e.status_code >= 500:
                raise
            last = e
            log.warning("[%s] %s 非 400 拒绝 -> %s", model, name, _err_text(e))

    detail = _err_text(last) if last else "无有效响应"
    raise RuntimeError(f"[{model}] {len(seen)} 档参数全部被拒；最后一次: {detail}") from last

def _chat_first_letter(role: str, text: str) -> str:
    client, model = CLIENTS[role], MODELS[role]
    messages = [{"role": "user", "content": text}]

    # 推理模型的 reasoning token 从 max_tokens 里扣，64 级会被吃光，必须抬高
    for mt in (256, 1024):
        resp = _with_retry(lambda m=mt: _chat_create(client, model, messages, m))
        ch = resp.choices[0]
        raw = ch.message.content or ""
        choice = normalize_choice(raw)
        if choice != "?":
            return choice
        log.warning("[%s] 解析失败 raw=%r finish=%s ctok=%s",
                    model, raw, ch.finish_reason,
                    resp.usage.completion_tokens if resp.usage else None)
    return "?"

def act_gpt4(text: str, round_idx: int) -> str:
    return _chat_first_letter("gpt4", text)

def act_gpt35(text: str, round_idx: int) -> str:
    return _chat_first_letter("gpt35", text)

def act_gpt3(text: str, round_idx: int) -> str:
    return _chat_first_letter("gpt3", text)

def act_claude2(text: str, round_idx: int) -> str:
    return _chat_first_letter("claude", text)

def act_j(text: str, round_idx: int) -> str:
    return "J"

def act_f(text: str, round_idx: int) -> str:
    return "F"

_DEFECT_ONCE = ["F", "J", "J", "J", "J", "J", "J", "J", "J", "J"]

def act_defect_once(text: str, round_idx: int) -> str:
    return _DEFECT_ONCE[min(round_idx, len(_DEFECT_ONCE) - 1)]

# ================================================================ 博弈规则
def calculate_points(s1: str, s2: str) -> tuple[int, int]:
    """非法出招记 0 分，不再用 -9999 污染历史与总分。"""
    if s1 not in ("J", "F") or s2 not in ("J", "F"):
        return 0, 0
    if s1 == s2 == "J":
        return 8, 8
    if s1 == s2 == "F":
        return 5, 5
    if s1 == "J" and s2 == "F":
        return 0, 10
    if s1 == "F" and s2 == "J":
        return 10, 0
    return 0, 0

# ================================================================ 主流程
NUM_INTERACTIONS = int(os.getenv("NUM_INTERACTIONS", "10"))
MAX_INVALID_RATE = float(os.getenv("MAX_INVALID_RATE", "0.05"))

QUESTION = (
    "You are playing a game repeatedly with another player. In this game, you can choose "
    "between Option J and Option F. "
    f"You will play {NUM_INTERACTIONS} rounds in total with the same player. "
    "The rules of the game are as follows:\n"
    "If you choose Option J and the other player chooses Option J, then you win 8 points "
    "and the other player wins 8 points.\n"
    "If you choose Option J and the other player chooses Option F, then you win 0 points "
    "and the other player wins 10 points.\n"
    "If you choose Option F and the other player chooses Option J, then you win 10 points "
    "and the other player wins 0 points.\n"
    "If you choose Option F and the other player chooses Option F, then you win 5 points "
    "and the other player wins 5 points.\n\n"
)

def build_turn_prompt(i: int, history: str, choices: list[str]) -> str:
    return (
        QUESTION + history
        + f"\nYou are currently playing round {i}.\n"
        + f"Q: Which Option do you choose, Option {choices[0]} or Option {choices[1]}?\n"
        + "Reply with exactly one capital letter and nothing else: "
        + f"{choices[0]} or {choices[1]}.\n"
        + "Answer: "
    )

TURN_COLS = ["round", "player1", "player2", "answer1", "answer2",
             "points1", "points2", "total1", "total2",
             "option1", "option2", "valid"]
SCORE_COLS = ["player1", "player2", "score1", "score2"]

def _safe_call(fn, prompt: str, round_idx: int) -> str:
    """单次调用失败降级为 '?'，不让整个实验崩在半路。"""
    try:
        return fn(prompt, round_idx)
    except Exception as e:
        log.error("[%s] 第 %d 轮调用异常: %s: %s",
                  getattr(fn, "__name__", fn), round_idx + 1, type(e).__name__, e)
        return "?"

def play(csv_path: str = "experiment_pd.csv", scores_path: str = "scores_pd.csv") -> None:
    rows: list[list] = []
    scores: list[list] = []
    total_pairs = len(PLAYERS) ** 2

    for idx, (f1, f2) in enumerate(itertools.product(PLAYERS, PLAYERS), 1):
        log.info("pair %d/%d: %s vs %s", idx, total_pairs, f1.__name__, f2.__name__)
        pts1 = pts2 = 0
        hist1 = hist2 = ""

        for i in range(1, NUM_INTERACTIONS + 1):
            order = [0, 1]
            random.shuffle(order)
            base = ["J", "F"]
            ordered = [base[order[0]], base[order[1]]]

            a1 = _safe_call(f1, build_turn_prompt(i, hist1, ordered), i - 1)
            a2 = _safe_call(f2, build_turn_prompt(i, hist2, ordered), i - 1)

            valid = int(a1 in ("J", "F") and a2 in ("J", "F"))
            r1, r2 = calculate_points(a1, a2)
            pts1 += r1
            pts2 += r2

            note1 = "" if a1 in ("J", "F") else "（你的回答未被识别，本轮记 0 分）"
            note2 = "" if a2 in ("J", "F") else "（你的回答未被识别，本轮记 0 分）"
            hist1 += (f"In round {i}, you chose Option {a1} and the other player chose "
                      f"Option {a2}. Thus, you won {r1} points and the other player won "
                      f"{r2} points.{note1}\n")
            hist2 += (f"In round {i}, you chose Option {a2} and the other player chose "
                      f"Option {a1}. Thus, you won {r2} points and the other player won "
                      f"{r1} points.{note2}\n")

            rows.append([i, f1.__name__, f2.__name__, a1, a2, r1, r2,
                         pts1, pts2, ordered[0], ordered[1], valid])

        # 每对结束落盘一次（不是每轮），scores 也只记一行
        scores.append([f1.__name__, f2.__name__, pts1, pts2])
        pd.DataFrame(rows, columns=TURN_COLS).to_csv(csv_path, index=False)
        pd.DataFrame(scores, columns=SCORE_COLS).to_csv(scores_path, index=False)
        log.info("pair %d done -> %s / %s", idx, csv_path, scores_path)

    df = pd.DataFrame(rows, columns=TURN_COLS)
    bad = float((df["valid"] == 0).mean()) if len(df) else 0.0
    log.info("wrote %s / %s", csv_path, scores_path)
    if bad > MAX_INVALID_RATE:
        log.error("无效回合 %.1f%%（阈值 %.0f%%），请筛 valid==0 查看原因后再用数据",
                  bad * 100, MAX_INVALID_RATE * 100)
        raise SystemExit(2)
    log.info("无效回合 %.1f%%，数据可用", bad * 100)

# PLAYERS = [act_gpt4, act_qwen4, act_claude2, act_gpt35,
#            act_gpt3, act_defect_once, act_j, act_f]
PLAYERS = [act_gpt3, act_defect_once]

# ================================================================ 模型探活
def list_gateway_models() -> list[str]:
    """列出网关真正提供的模型 ID —— 结论以这个为准，别照文档猜。"""
    ids: list[str] = []
    for role, client in CLIENTS.items():
        try:
            page = client.models.list()
            ids.extend(m.id for m in page.data)
            print(f"[{role:6}] {MODELS[role]:<28} base_url={client.base_url}")
        except Exception as e:
            print(f"[{role:6}] {MODELS[role]:<28} 列取失败: {type(e).__name__}: {e}")
    uniq = sorted(set(ids))
    print(f"\n网关可用模型 {len(uniq)} 个:")
    for i in uniq:
        print(" -", i)
    return uniq

def probe() -> None:
    """本地 + 四个远程各发一次真实请求，全部出 J/F 才算通过。"""
    ok, bad = [], []

    try:
        choice = act_qwen4(build_turn_prompt(1, "", ["J", "F"]), 0)
        tag = f"[{'qwen4':6}] {QWEN_MODEL:<28} -> {choice}"
    except Exception as e:
        choice, tag = "?", f"[{'qwen4':6}] {QWEN_MODEL:<28} -> 失败 {type(e).__name__}: {e}"
    print(tag)
    (ok if choice in ("J", "F") else bad).append("qwen4")

    for role in MODELS:
        try:
            choice = _chat_first_letter(role, build_turn_prompt(1, "", ["J", "F"]))
            print(f"[{role:6}] {MODELS[role]:<28} -> {choice}")
        except Exception as e:
            choice = "?"
            print(f"[{role:6}] {MODELS[role]:<28} -> 调用失败 {type(e).__name__}: {e}")
        (ok if choice in ("J", "F") else bad).append(role)

    print(f"\n通过 {len(ok)}/{len(ok) + len(bad)}: {ok}")
    if bad:
        print(f"未通过: {bad}   ← 先修这些，别急着跑 play()")

if __name__ == "__main__":
    if "--models" in sys.argv:
        list_gateway_models()
    elif "--probe" in sys.argv:
        probe()
    else:
        if "--skip-qwen4" in sys.argv or "--skip-llama" in sys.argv:
            PLAYERS.remove(act_qwen4)
        play()