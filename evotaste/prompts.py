"""The prompt a model is given: one system sentence and the question, through the model's chat template with thinking
disabled. The trainer scores exactly the ids built here."""

from __future__ import annotations

SYSTEM_PROMPT = "Reason step by step, then give your final answer in exactly the form the problem asks for."
THINK_OFF = "<think>\n\n</think>\n\n"  # the end of a prompt whose template honoured enable_thinking=False


def prompt_text(tokenizer, question: str, system: str = SYSTEM_PROMPT) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def prompt_ids(tokenizer, question: str, system: str = SYSTEM_PROMPT) -> list[int]:
    return tokenizer(prompt_text(tokenizer, question, system), add_special_tokens=False).input_ids


def check_template(tokenizer, thinking_switch: bool, model: str) -> None:
    """Refuse a chat template that does not do what the model profile says: with a thinking switch, a prompt must end
    with the empty think block that enable_thinking=False writes; without one (a non-thinking model, whose template
    ignores the flag), it must hold no think tag at all."""
    text = prompt_text(tokenizer, "q")
    ok = text.endswith(THINK_OFF) if thinking_switch else "<think>" not in text and "</think>" not in text
    if not ok:
        raise SystemExit(f"{model}: the chat template does not match the profile's thinking_switch "
                         f"{thinking_switch} (a prompt ends {text[-40:]!r})")
