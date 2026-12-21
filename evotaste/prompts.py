"""The chat template's side of a prompt: every prompt goes through the model's chat template with thinking disabled
(episode.conversation), and the template must do what the model profile says."""

from __future__ import annotations

THINK_OFF = "<think>\n\n</think>\n\n"  # the end of a prompt whose template honoured enable_thinking=False


def check_template(tokenizer, thinking_switch: bool, model: str) -> None:
    """Refuse a chat template that does not do what the model profile says: with a thinking switch, a prompt must end
    with the empty think block that enable_thinking=False writes; without one (a non-thinking model, whose template
    ignores the flag), it must hold no think tag at all."""
    text = tokenizer.apply_chat_template([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ok = text.endswith(THINK_OFF) if thinking_switch else "<think>" not in text and "</think>" not in text
    if not ok:
        raise SystemExit(f"{model}: the chat template does not match the profile's thinking_switch "
                         f"{thinking_switch} (a prompt ends {text[-40:]!r})")
