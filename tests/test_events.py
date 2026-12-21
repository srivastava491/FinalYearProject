import os
import tempfile
import unittest

from rag.events import EventBus, PageEvent, PageEventKind
from scraper import NITKKRScraper


def make_event(path="extracted_text/x.txt"):
    return PageEvent(PageEventKind.ADDED, "http://u", path, "h")


class EventBusTests(unittest.TestCase):
    def test_handlers_called_in_order(self):
        bus, seen = EventBus(), []
        bus.subscribe(lambda e: seen.append(("a", e.text_file)))
        bus.subscribe(lambda e: seen.append(("b", e.text_file)))
        bus.publish(make_event())
        self.assertEqual(seen, [("a", "extracted_text/x.txt"), ("b", "extracted_text/x.txt")])

    def test_failing_handler_does_not_stop_others(self):
        bus, seen = EventBus(), []

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe(bad)
        bus.subscribe(lambda e: seen.append(e))
        with self.assertLogs("rag.events", level="ERROR"):
            bus.publish(make_event())
        self.assertEqual(len(seen), 1)

    def test_unsubscribe(self):
        bus, seen = EventBus(), []
        unsubscribe = bus.subscribe(seen.append)
        unsubscribe()
        bus.publish(make_event())
        self.assertEqual(seen, [])


class ScraperPublishesEventsTests(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    @staticmethod
    def page(text):
        return {"url": "https://nitkkr.ac.in/some-page/", "title": "T", "description": "",
                "text": text, "word_count": len(text.split())}

    def test_added_changed_and_unchanged(self):
        bus, events = EventBus(), []
        bus.subscribe(events.append)
        scraper = NITKKRScraper(event_bus=bus)

        path = scraper.save_extracted_text(self.page("first version of the page"))
        scraper.save_extracted_text(self.page("first version of the page"))   # identical rewrite
        scraper.save_extracted_text(self.page("second version of the page"))

        self.assertEqual([e.kind for e in events], [PageEventKind.ADDED, PageEventKind.CHANGED])
        self.assertTrue(all(e.text_file == path for e in events))
        self.assertNotEqual(events[0].content_hash, events[1].content_hash)

    def test_no_bus_is_silent_and_return_value_unchanged(self):
        path = NITKKRScraper().save_extracted_text(self.page("hello world"))
        self.assertEqual(path, "extracted_text/_some-page_.txt")
        self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
