"""Read the finished page the way a person sees it: texts, numbers and elements."""

import json
import re
from html.parser import HTMLParser

from bondrisk.words import WORDS

INLINE = {"span", "button", "sub", "a"}  # they do not break a sentence
VOID = {"meta", "input", "br"}  # elements without an end

# A name of a bond, a number, or a count written as a word
NUMBER = re.compile(
    r"\b[A-Z]{2}\d{4}\b|\d+(?:,\d{3})*(?:\.\d+)?"
    rf"|\b(?:once|twice|(?:{'|'.join(WORDS)})(?: times)?)\b",
    re.IGNORECASE,
)


class Page(HTMLParser):
    """Texts and elements of a page. A mistake in the order of the tags is an error.

    texts: list of (names, text), where names are the tags, classes and ids of all elements around
    the text. Descriptions for screen readers count as texts. Hard spaces look like ordinary ones.
    raw: the same texts as they are in the file.
    elements: list of (tag, attributes, names around the element).
    steps: data of the slider keyed by its position, script and style: contents of these elements.
    """

    def __init__(self, html):
        super().__init__()
        self.open, self.texts, self.elements, self.last = [], [], [], None
        self.script = self.style = ""
        self.feed(html)
        self.close()
        assert self.open == [], f"not closed: {self.open}"
        self.raw = self.texts
        self.texts = [(names, " ".join(text.split())) for names, text in self.texts]
        self.steps = {int(position): step for position, step in json.loads(self.steps).items()}

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        around = [name for *_, names in self.open for name in names]
        self.elements.append((tag, attributes, around))
        for name in ("aria-label", "aria-valuetext"):
            if name in attributes:
                self.texts.append(([*around, tag, name], attributes[name]))
                self.last = None
        if tag not in VOID:
            names = [tag, *(attributes.get("class") or "").split(), attributes.get("id", "")]
            self.open.append((tag, len(self.elements), names))

    def handle_endtag(self, tag):
        opened, *_ = self.open.pop()
        assert opened == tag, f"</{tag}> closes <{opened}>"

    def handle_data(self, content):
        if not content.strip():
            return
        names = [name for *_, names in self.open for name in names]
        if "steps" in names:
            self.steps = content
        elif "script" in names:
            self.script += content
        elif "style" in names:
            self.style += content
        else:
            block = next(number for tag, number, _ in reversed(self.open) if tag not in INLINE)
            if block == self.last:
                self.texts[-1] = (self.texts[-1][0], self.texts[-1][1] + content)
            else:
                self.texts.append((names, content))
            self.last = block

    def sentences(self):
        return [text for _, text in self.texts]

    def with_attribute(self, name):
        """All values of an attribute, in order."""
        return [attributes[name] for _, attributes, _ in self.elements if name in attributes]
