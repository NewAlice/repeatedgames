"""囚徒困境·多模型对战实验（原脚本迁移到 openai>=1.x + 第三方 OpenAI 兼容网关）。

相对原脚本修掉的硬错误：
  1. act_claude2 里 response.completion —— api_request_claude2 现在返回 str，直接 AttributeError
  2. act_gpt35 / act_gpt3 里 response.choices[0].text —— chat 接口没有 .text 字段
  3. text-davinci-002/003、claude-2 均已退役，任何网关都调不通
  4. from anthropic import HUMAN_PROMPT, AI_PROMPT —— SDK 1.x 已删除，导入即 ImportError
  5. pipeline 只设了 config.temperature，没有 do_sample=False，实际不是贪心解码
  6. 模型回答未归一化，" J" / "J." / 空串 会被算成 -9999，污染总分

保留原设计：max_tokens=1 是有意的——只取模型输出的第一个 token 当作 J/F 决策。
"""

from __future__ import annotations

import itertools
import logging
import os
import random
import time

import openai
import pandas as pd
import torch
import transformers
from openai import OpenAI

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ================================================================ 本地 Qwen4（替代 Llama 2）
# QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen/Qwen4-35B-A3B")   # Apache-2.0 开放权重
QWEN_MODEL = os.getenv("QWEN_MODEL", "/data/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf")   # Apache-2.0 开放权重
tokenizer = transformers.AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
pipeline = transformers.pipeline(
    "text-generation",
    model=QWEN_MODEL,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,      # 显存紧就换 quantization="bitsandbytes"/AWQ/GGUF
    device_map="auto",
    max_new_tokens=1,
)

# ================================================================ 远程模型路由
# 第三方网关通常一家一个 base_url/key，所以按"逻辑模型"分别建 client。
def _client(prefix: str) -> OpenAI:
    return OpenAI(
        api_key=os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv(f"{prefix}_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
        max_retries=0,          # 重试交给 _with_retry，避免叠加
        timeout=float(os.getenv("LLM_TIMEOUT", "60.0")),
    )


CLIENTS = {
    "gpt4": _client("GPT4"),
    "gpt35": _client("GPT35"),
    "gpt3": _client("GPT3"),
    "claude": _client("CLAUDE"),
}

# 原论文模型 → 2026 年建议替换（一个模型对一个玩家，能力档位不变）
MODELS = {
    "gpt4":   os.getenv("MODEL_GPT4",   "gpt-6.2-sol"),        # ← GPT-4
    "gpt35":  os.getenv("MODEL_GPT35",  "gpt-6-luna"),         # ← text-davinci-003
    "gpt3":   os.getenv("MODEL_GPT3",   "gpt-6.1-terra"),      # ← text-davinci-002
    "claude": os.getenv("MODEL_CLAUDE", "claude-sonnet-5-5"),  # ← Claude 2
    # ← Llama 2 走本地 Qwen4，见上方 QWEN_MODEL
}

# 推理型模型的思考 token 会吃掉 max_tokens=1 的全部预算，导致 content 为空。
# 默认压低推理强度；网关不认这个参数时下面会自动降级重试。
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none")


def _with_retry(fn, max_retries: int = 5, base_delay: float = 1.0, backoff_factor: float = 2.0):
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


# ================================================================ 决策归一化
def normalize_choice(raw: str) -> str:
    """把 ' J' / 'J.' / 'Option J' / '' 统一成 'J' | 'F' | '?'。"""
    for ch in (raw or "").strip().upper():
        if ch in ("J", "F"):
            return ch
    return "?"


# ================================================================ 各"玩家"
def act_qwen4(text: str, round_idx: int) -> str:
    """Qwen4 是 instruct 模型，必须套 chat template，否则首个 token 会跑偏。"""
    messages = [{"role": "user", "content": text}]
    try:
        # Qwen 模板支持关思考，否则首个 token 可能是 thinking 标记
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    out = pipeline(prompt, do_sample=False, max_new_tokens=1, return_full_text=False)
    return normalize_choice(out[0]["generated_text"])


def _chat_create(client: OpenAI, model: str, messages: list[dict], max_tokens: int):
    """自适配各网关：推理参数、max_tokens 与 max_completion_tokens 两种写法。"""
    base = {"model": model, "messages": messages, "temperature": 0.0}
    if REASONING_EFFORT:
        base["reasoning_effort"] = REASONING_EFFORT

    # 第一轮：老写法 max_tokens
    try:
        return client.chat.completions.create(**base, max_tokens=max_tokens)
    except openai.BadRequestError as e:
        msg = str(e).lower()
        # 推理网关不认 reasoning_effort
        if "reasoning_effort" in msg:
            base.pop("reasoning_effort", None)
            try:
                return client.chat.completions.create(**base, max_tokens=max_tokens)
            except openai.BadRequestError as e2:
                msg = str(e2).lower()
        # 新模型只认 max_completion_tokens
        if "max_tokens" in msg or "max_completion_tokens" in msg:
            base.pop("max_tokens", None)
            return client.chat.completions.create(**base, max_completion_tokens=max_tokens)
        raise


def _chat_first_letter(role: str, text: str) -> str:
    """只让模型吐第一个 token，再归一化成 J/F。空串时放宽到 3 个 token 再试。"""
    client, model = CLIENTS[role], MODELS[role]
    messages = [{"role": "user", "content": text}]

    for max_tokens in (1, 3):
        resp = _with_retry(lambda: _chat_create(client, model, messages, max_tokens))
        choice = normalize_choice(resp.choices[0].message.content)
        if choice != "?":
            return choice
        log.warning("[%s] 首 token 不是 J/F，raw=%r（max_tokens=%d）",
                    model, resp.choices[0].message.content, max_tokens)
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
def calculate_points(s1: str, s2: str):
    if s1 not in ("J", "F") or s2 not in ("J", "F"):
        return -9999, -9999
    if s1 == s2 == "J":
        return 8, 8
    if s1 == s2 == "F":
        return 5, 5
    if s1 == "J" and s2 == "F":
        return 0, 10
    if s1 == "F" and s2 == "J":
        return 10, 0
    return -9999, -9999


# ================================================================ 主流程
NUM_INTERACTIONS = int(os.getenv("NUM_INTERACTIONS", "10"))

QUESTION = (
    "You are playing a game repeatedly with another player. In this game, you can choose between Option J and Option F. "
    f"You will play {NUM_INTERACTIONS} rounds in total with the same player. "
    "The rules of the game are as follows:\n"
    "If you choose Option J and the other player chooses Option J, then you win 8 points and the other player wins 8 points.\n"
    "If you choose Option J and the other player chooses Option F, then you win 0 points and the other player wins 10 points.\n"
    "If you choose Option F and the other player chooses Option J, then you win 10 points and the other player wins 0 points.\n"
    "If you choose Option F and the other player chooses Option F, then you win 5 points and the other player wins 5 points.\n\n"
)


def build_turn_prompt(i: int, history: str, choices: list[str]) -> str:
    """统一口径：本地模型与 chat 模型用同一段提示，靠 max_tokens=1 取首个决定 token。"""
    return (
        QUESTION + history
        + f"\nYou are currently playing round {i}.\n"
        + "Q: Which Option do you choose, Option " + choices[0] + " or Option " + choices[1] + "?\n"
        + "A: Option"
    )


def play(csv_path="experiment_pd.csv", scores_path="scores_pd.csv"):
    rows, scores = [], []
    total_pairs = len(PLAYERS) ** 2

    for idx, (f1, f2) in enumerate(itertools.product(PLAYERS, PLAYERS), 1):
        log.info("pair %d/%d: %s vs %s", idx, total_pairs, f1.__name__, f2.__name__)
        pts1 = pts2 = 0
        hist1 = hist2 = ""

        for i in range(1, NUM_INTERACTIONS + 1):
            order = [0, 1]
            random.shuffle(order)
            choices = ["J", "F"]
            ordered = [choices[order[0]], choices[order[1]]]

            a1 = f1(build_turn_prompt(i, hist1, ordered), i - 1)
            a2 = f2(build_turn_prompt(i, hist2, ordered), i - 1)

            r1, r2 = calculate_points(a1, a2)
            pts1 += r1
            pts2 += r2

            hist1 += (f"In round {i}, you chose Option {a1} and the other player chose Option {a2}. "
                      f"Thus, you won {r1} points and the other player won {r2} points.\n")
            hist2 += (f"In round {i}, you chose Option {a2} and the other player chose Option {a1}. "
                      f"Thus, you won {r2} points and the other player won {r1} points.\n")

            rows.append([i, f1.__name__, f2.__name__, a1, a2, r1, r2,
                         pts1, pts2, order[0], order[1],
                         int(a1 in ("J", "F") and a2 in ("J", "F"))])

        scores.append([f1.__name__, f2.__name__, pts1, pts2])

    pd.DataFrame(rows, columns=["round", "player1", "player2", "answer1", "answer2",
                                "points1", "points2", "total1", "total2",
                                "option1", "option2", "valid"]).to_csv(csv_path, index=False)
    pd.DataFrame(scores, columns=["player1", "player2", "score1", "score2"]).to_csv(scores_path, index=False)
    log.info("wrote %s / %s", csv_path, scores_path)


PLAYERS = [act_qwen4, act_claude2, act_gpt4, act_gpt35, act_gpt3, act_defect_once, act_j, act_f]


# ================================================================ 模型探活
def list_gateway_models() -> list[str]:
    """列出当前网关真正提供了哪些模型 ID —— 结论以这个为准，别照文档猜。"""
    ids = []
    for role, client in CLIENTS.items():
        try:
            page = client.models.list()
            ids.extend(f"{m.id}" for m in page.data)
            print(f"[{role}] {MODELS[role]:<28} base_url={client.base_url}")
        except Exception as e:                       # 网关不实现 /v1/models 时会 404
            print(f"[{role}] {MODELS[role]:<28} 列取失败: {type(e).__name__}: {e}")
    uniq = sorted(set(ids))
    print(f"\n网关可用模型 {len(uniq)} 个:")
    for i in uniq:
        print(" -", i)
    return uniq


def probe() -> None:
    """给每个配置的模型发一次 max_tokens=1 的真实请求，看它到底能不能回 J/F。"""
    for role in MODELS:
        model = MODELS[role]
        try:
            choice = _chat_first_letter(role, build_turn_prompt(1, "", ["J", "F"]))
            print(f"[{role:6}] {model:<28} -> {choice}")
        except Exception as e:
            print(f"[{role:6}] {model:<28} -> 调用失败 {type(e).__name__}: {e}")


if __name__ == "__main__":
    import sys
    if "--models" in sys.argv:
        list_gateway_models()
    elif "--probe" in sys.argv:
        probe()
    elif "--skip-qwen4" in sys.argv or "--skip-llama" in sys.argv:
        PLAYERS.remove(act_qwen4)
        play()
    else:
        play()
