"""End to end: scraper -> EventBus -> IndexUpdater -> VectorEmbeddingSystem (manifest-based update).

Runs in a temp directory with a deterministic fake encoder: no model download, no network.
"""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rag.events import EventBus
from rag.indexing import IndexUpdater
from rag.models import ModelRegistry
from scraper import NITKKRScraper
from vector_embeddings import VectorEmbeddingSystem

DIM = 256


class HashingEncoder:
    """Bag-of-words hashing encoder; texts sharing words are close in L2."""

    def get_sentence_embedding_dimension(self):
        return DIM

    def encode(self, text):
        v = np.zeros(DIM, dtype="float32")
        for word in text.lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v


def page(url, text):
    return {"url": url, "title": url, "description": "", "text": text, "word_count": len(text.split())}


def filler(word, n=300):
    return " ".join(f"{word}{i % 7}" for i in range(n))   # several chunks (chunk_size=120)


class IncrementalUpdateE2E(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        ModelRegistry.clear()
        ModelRegistry._loader_override = lambda kind, name: HashingEncoder()

    def tearDown(self):
        ModelRegistry.clear()
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def key(self, name):
        return str(Path("extracted_text") / name)

    def test_changed_added_and_unchanged_pages(self):
        # --- initial crawl + full index (no bus) ---
        plain = NITKKRScraper()
        plain.save_extracted_text(page("https://nitkkr.ac.in/page-a/", filler("zebra")))
        plain.save_extracted_text(page("https://nitkkr.ac.in/page-b/", filler("walrus")))
        system = VectorEmbeddingSystem()
        system.generate_embeddings(system.load_scraped_data())
        system.save_vector_store()

        a_key, b_key, c_key = self.key("_page-a_.txt"), self.key("_page-b_.txt"), self.key("_page-c_.txt")
        old_a_ids = list(system.manifest[a_key])
        old_b_ids = list(system.manifest[b_key])
        self.assertGreater(len(old_a_ids), 1)
        next_id_before = system.next_chunk_id

        # --- second crawl, with the Observer wired up ---
        bus, events = EventBus(), []
        bus.subscribe(events.append)
        updater = IndexUpdater(system)
        updater.attach(bus)
        scraper = NITKKRScraper(event_bus=bus)
        scraper.save_extracted_text(page("https://nitkkr.ac.in/page-a/", filler("quokka")))    # changed
        scraper.save_extracted_text(page("https://nitkkr.ac.in/page-b/", filler("walrus")))    # unchanged
        scraper.save_extracted_text(page("https://nitkkr.ac.in/page-c/", filler("ocelot")))    # added
        self.assertEqual(len(events), 2)   # b produced no event

        self.assertEqual(updater.flush(), 2)

        # --- manifest / metadata ---
        self.assertEqual(system.manifest[b_key], old_b_ids)
        new_a_ids = system.manifest[a_key]
        self.assertTrue(new_a_ids)
        self.assertFalse(set(new_a_ids) & set(old_a_ids))
        for cid in old_a_ids:
            self.assertNotIn(cid, system.metadata)
        self.assertIn(c_key, system.manifest)
        self.assertGreater(system.next_chunk_id, next_id_before)
        self.assertEqual(set(system.manifest), {a_key, b_key, c_key})
        live = {cid for ids in system.manifest.values() for cid in ids}
        self.assertEqual(live, set(system.metadata))   # manifest and metadata agree

        # --- persisted state matches memory ---
        self.assertEqual({int(k) for k in json.loads(Path("vector_store/metadata.json").read_text(encoding="utf-8"))},
                         set(system.metadata))
        self.assertEqual(json.loads(Path("vector_store/manifest.json").read_text(encoding="utf-8")), system.manifest)
        self.assertEqual(json.loads(Path("vector_store/model_info.json").read_text(encoding="utf-8"))["next_chunk_id"],
                         system.next_chunk_id)

        # --- search behaviour, in memory and after a reload ---
        reloaded = VectorEmbeddingSystem()
        self.assertTrue(reloaded.load_vector_store())
        for sys_ in (system, reloaded):
            top_new = sys_.search("quokka0 quokka1 quokka2", k=3)
            self.assertTrue(top_new)
            self.assertEqual(top_new[0]["source_file"], a_key)
            self.assertNotIn(top_new[0]["id"], old_a_ids)

            for hit in sys_.search("zebra0 zebra1 zebra2", k=5):
                self.assertNotIn(hit["id"], old_a_ids)          # no stale chunks of the old a.txt
                self.assertIn(hit["id"], sys_.metadata)

            self.assertEqual(sys_.search("ocelot0 ocelot1", k=1)[0]["source_file"], c_key)
            self.assertEqual(len(sys_.search("zebra0", k=5)), 5)  # stale vectors do not shrink the result

    def test_update_document_twice_and_save_flag(self):
        NITKKRScraper().save_extracted_text(page("https://nitkkr.ac.in/page-a/", filler("zebra")))
        system = VectorEmbeddingSystem()
        system.generate_embeddings(system.load_scraped_data())
        system.save_vector_store()
        a_key = self.key("_page-a_.txt")
        before = Path("vector_store/manifest.json").read_text(encoding="utf-8")

        self.assertTrue(system.update_document(a_key, save=False))
        self.assertEqual(Path("vector_store/manifest.json").read_text(encoding="utf-8"), before)  # not saved
        self.assertTrue(system.update_document(a_key))                                           # saved
        self.assertNotEqual(Path("vector_store/manifest.json").read_text(encoding="utf-8"), before)
        self.assertEqual(len(system.manifest[a_key]), len(system.metadata))

    def test_update_missing_file_returns_false(self):
        system = VectorEmbeddingSystem()
        self.assertFalse(system.update_document("extracted_text/nope.txt"))


if __name__ == "__main__":
    unittest.main()
