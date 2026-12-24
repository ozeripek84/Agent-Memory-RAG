"""From a conversation to facts about the user: by rules, or with a language model."""

import re

from .data import Conversation

SENTENCE = re.compile(r"(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<!\bSt\.)(?<=[.!?])\s+|\n+")
ABOUT_ME = re.compile(r"\b(?:I|I'm|I've|I'd|I'll|[Mm]y|[Mm]ine|[Ww]e|[Ww]e're|[Ww]e've|[Oo]ur)\b")
HAPPENED = re.compile(r"\bI(?:'ve| have| had| got| was| did| went| bought| \w+ed)\b|\bmy (?:new|old|own)\b")
ASKING = re.compile(
    r"^(?:(?:hi|hey|hello|ok|okay|great|thanks|thank you|sure|yes|no)\b[^a-z]*)?"
    r"(?:can|could|would|will|do|does|did|is|are|what|which|how|where|who|why|when|please|should)\b",
    re.I,
)
EMPTY = re.compile(
    r"^(?:thanks|thank you|that's (?:great|really)|that sounds|sounds|great|perfect|i think i'll go)\b", re.I
)
POINTING = re.compile(r"^(?:He|She|They|It|That|This|These|Those)\b")


Fact = tuple[tuple[str, ...], str]  # the messages it was taken from, and the text


def by_rules(conversation: Conversation) -> list[Fact]:
    """Sentences in which the user says something about themselves. Costs no model call."""
    found: list[Fact] = []
    for message in conversation.messages:
        if message.role != "user":
            continue
        for sentence in map(str.strip, SENTENCE.split(message.text)):
            if len(sentence) < 12 or len(sentence) > 600:
                continue  # a greeting, or a pasted document
            question = sentence.endswith("?")
            if ABOUT_ME.search(sentence):
                told = HAPPENED.search(sentence) if question or ASKING.match(sentence) else not EMPTY.match(sentence)
                if told:
                    found.append(((message.id,), sentence))
            elif POINTING.match(sentence) and not question and found:
                # "She moved to Chicago." says nothing without the sentence before it.
                sources, before = found[-1]
                if len(before) > 300:
                    sources, before = (), ""
                # It then has two sources, and forgetting either of them must remove it.
                found.append((tuple(dict.fromkeys((*sources, message.id))), f"{before} {sentence}".strip()))
    return found


PROMPT = """You keep the memory of an assistant. From the messages of one user, write down every fact about the user:
events, possessions, numbers, prices, places, people, habits, plans and preferences.
Each fact is one short sentence that can be understood alone: write names instead of pronouns, begin with "The user",
keep every number, name and date exactly as it was said. Leave out questions and requests that tell nothing about the
user. If there is nothing to remember, return an empty list."""

FORM = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["facts"],
    "additionalProperties": False,
}


class ByModel:
    """The same with a language model, one call per conversation."""

    def __init__(self, model) -> None:
        self.model, self.tokens_in, self.tokens_out = model, 0, 0

    def __call__(self, conversation: Conversation) -> list[Fact]:
        said = [message for message in conversation.messages if message.role == "user"]
        if not said:
            return []
        text = "\n\n".join(message.text[:2000] for message in said)
        answer, read, written = self.model.ask(PROMPT, f"Date: {conversation.at:%Y-%m-%d}\n\n{text}", FORM)
        self.tokens_in += read
        self.tokens_out += written
        # Every message of the conversation is a source: which one a model used is something only it could say, and
        # what it says is no proof. So forgetting one message removes all of these facts, and the rest is read again.
        sources = tuple(message.id for message in said)
        return [(sources, fact.strip()) for fact in answer["facts"] if fact.strip()]
