"""Subscriber that re-embeds pages announced by the scraper."""
import logging
from pathlib import Path
from typing import Dict

from rag.events import EventBus, PageEvent

logger = logging.getLogger(__name__)


class IndexUpdater:
    """Queues changed/added text files and re-embeds them through the manifest.

    Paths are always normalised through ``Path`` so they match the manifest keys
    (``str(Path)``; backslashes on Windows) and old chunks are replaced, not duplicated.
    """

    def __init__(self, embedding_system, batch: bool = True) -> None:
        self.embedding_system = embedding_system
        self.batch = batch
        self._queue: Dict[str, None] = {}   # ordered, de-duplicated

    def attach(self, bus: EventBus):
        return bus.subscribe(self.on_page_event)

    def on_page_event(self, event: PageEvent) -> None:
        self._queue[str(Path(event.text_file))] = None
        if not self.batch:
            self.flush()

    def flush(self) -> int:
        """Re-embed every queued file, save the store once, return the number updated."""
        queued = list(self._queue)
        self._queue.clear()
        updated = 0
        for path in queued:
            if self.embedding_system.update_document(path, save=False):
                updated += 1
            else:
                logger.error(f"Index update failed for {path}")
        if updated:
            self.embedding_system.save_vector_store()
        return updated
