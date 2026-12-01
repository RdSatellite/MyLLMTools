from sgllm.store import HasText


class TextData:
    @classmethod
    def get_text(cls, payload) -> str:
        return str(payload)

    @classmethod
    def text_column(cls) -> str:
        return "text"


def test_has_text_isinstance():
    assert isinstance(TextData(), HasText)

    class NoText:
        @classmethod
        def get_text(cls, payload) -> str:
            return ""

    assert not isinstance(NoText(), HasText)
