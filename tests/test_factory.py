import unittest
from unittest import mock

import groq_llm
from rag.llm import factory
from rag.llm.groq_provider import GroqProvider
from rag.llm.template_provider import TemplateProvider
from tests.fakes import FakeGroqService


class FakeConfig:
    GROQ_API_KEY = None
    GROQ_MODEL = "m"


class FactoryTests(unittest.TestCase):
    def test_no_key_falls_back_to_template(self):
        with mock.patch.object(groq_llm, "create_groq_service", return_value=None):
            p = factory.create_llm_provider("groq", FakeConfig)
        self.assertIsInstance(p, TemplateProvider)

    def test_groq_when_service_builds(self):
        class Cfg(FakeConfig):
            GROQ_API_KEY = "k"
        with mock.patch.object(groq_llm, "create_groq_service", return_value=FakeGroqService()) as m:
            p = factory.create_llm_provider("groq", Cfg, model="mm")
        self.assertIsInstance(p, GroqProvider)
        m.assert_called_once_with(api_key="k", model="mm")

    def test_service_creation_exception_falls_back(self):
        with mock.patch.object(groq_llm, "create_groq_service", side_effect=RuntimeError("x")):
            self.assertIsInstance(factory.create_llm_provider("groq", FakeConfig), TemplateProvider)

    def test_template(self):
        self.assertIsInstance(factory.create_llm_provider("template", FakeConfig), TemplateProvider)

    def test_auto_picks_by_key(self):
        class Cfg(FakeConfig):
            GROQ_API_KEY = "k"
        self.assertIsInstance(factory.create_llm_provider("auto", FakeConfig), TemplateProvider)
        with mock.patch.object(groq_llm, "create_groq_service", return_value=FakeGroqService()):
            self.assertIsInstance(factory.create_llm_provider("auto", Cfg), GroqProvider)

    def test_unknown_name_raises(self):
        with self.assertRaises(ValueError):
            factory.create_llm_provider("nope", FakeConfig)

    def test_register_provider(self):
        sentinel = TemplateProvider()
        factory.register_provider("custom", lambda cfg, model: sentinel)
        try:
            self.assertIs(factory.create_llm_provider("custom", FakeConfig), sentinel)
        finally:
            factory._BUILDERS.pop("custom", None)


if __name__ == "__main__":
    unittest.main()
