from dataclasses import dataclass

from torchtitan.components.tokenizer import HuggingFaceTokenizer


class Inkling2Tokenizer(HuggingFaceTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        pass

    def set_chat_template(self, template: str) -> None:
        self._chat_template = template

    def apply_chat_template(self, messages, **kwargs) -> str:
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered, _ = render_jinja_template(conversations=[list(messages)], chat_template=self._chat_template, **kwargs)
        return rendered[0]
