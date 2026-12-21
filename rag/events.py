"""Observer pattern: the scraper publishes page events, subscribers react (pattern 6)."""
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List

logger = logging.getLogger(__name__)


class PageEventKind(str, Enum):
    ADDED = "added"
    CHANGED = "changed"


@dataclass(frozen=True)
class PageEvent:
    kind: PageEventKind
    url: str
    text_file: str      # path as written by the scraper, e.g. "extracted_text/_fee-structure_.txt"
    content_hash: str   # sha256 of the bytes written


Subscriber = Callable[[PageEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: List[Subscriber] = []

    def subscribe(self, handler: Subscriber) -> Callable[[], None]:
        """Register a handler; returns a function that unsubscribes it."""
        self._subscribers.append(handler)

        def unsubscribe() -> None:
            if handler in self._subscribers:
                self._subscribers.remove(handler)

        return unsubscribe

    def publish(self, event: PageEvent) -> None:
        """Call handlers in subscription order. A failing handler is logged and
        never stops the publisher or the remaining handlers."""
        for handler in list(self._subscribers):
            try:
                handler(event)
            except Exception as exc:
                logger.error(f"Event handler {handler!r} failed for {event.text_file}: {exc}")
