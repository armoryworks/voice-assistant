import re
from difflib import SequenceMatcher

SLEEP_WORDS = ("go to sleep", "that's all for now", "that is all for now", "goodbye")
DECLINE = ("none", "neither", "nothing", "not now", "later", "no thanks", "no thank you")
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
CARDINALS = (("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"))
COUNTED_AFTER = ("number", "item", "option", "task")
AGREE = {"yes", "yeah", "yep", "sure", "okay", "ok", "please"}
ASKING = {"about", "what", "what's", "which", "why", "how", "tell", "explain", "describe"}
COMMON = {"about", "from", "into", "with", "that", "this", "your", "site", "work", "task", "item", "pending", "something"}
_WORD = re.compile(r"[a-z0-9']+")


def words_of(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _find(text: str, phrases, loose: float) -> re.Match | None:
    """Last word of the first run of words that sounds like one of the phrases."""
    found = list(_WORD.finditer(text.lower()))
    for phrase in phrases:
        wanted = words_of(phrase)
        for at in range(len(found) - len(wanted) + 1):
            heard = " ".join(m.group() for m in found[at : at + len(wanted)])
            if SequenceMatcher(None, heard, " ".join(wanted)).ratio() >= loose:
                return found[at + len(wanted) - 1]
    return None


def after_wake(text: str, wake_words) -> str | None:
    """What was said after the wake word, or None if it was not said."""
    last = _find(text, wake_words, 0.75)
    return None if last is None else text[last.end():].lstrip(" ,.!?:;-")


def asks_sleep(text: str, sleep_words) -> bool:
    longest = max((len(words_of(p)) for p in sleep_words), default=0)
    return len(words_of(text)) <= longest + 3 and _find(text, sleep_words, 0.85) is not None


def pick(text: str, options: list[dict]) -> tuple[str | None, bool]:
    """(id of the option the words point at, whether they turned every option down)."""
    words = words_of(text)
    if _find(text, DECLINE, 0.9) is not None:
        return None, True
    if ASKING & set(words):
        return None, False
    by_place = {k for k, name in enumerate(ORDINALS[: len(options)]) if name in words}
    if "last" in words:
        by_place.add(len(options) - 1)
    by_count = {
        k
        for k, names in enumerate(CARDINALS[: len(options)])
        for at, word in enumerate(words)
        if word in names and (word != "one" or at == 0 or words[at - 1] in COUNTED_AFTER)
    }
    titles = [{w for w in words_of(o.get("title", "")) if len(w) > 3 and w not in COMMON} for o in options]
    by_title = {k for k, own in enumerate(titles) if (own - set().union(*titles[:k], *titles[k + 1 :])) & set(words)}
    for hits in (by_place, by_count, by_title):
        if len(hits) == 1:
            return str(options[hits.pop()]["id"]), False
    if len(options) == 1 and AGREE & set(words):
        return str(options[0]["id"]), False
    return None, False
