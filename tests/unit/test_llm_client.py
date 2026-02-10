import types
import unittest
from unittest.mock import patch

from src.integrations.llm_client import LLMClient


class _FakeChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, *args, **kwargs):
        return {"ok": True}


class LLMClientTests(unittest.TestCase):
    @patch("src.integrations.llm_client.dotenv_values")
    def test_from_env_reads_values(self, mock_dotenv_values):
        mock_dotenv_values.return_value = {
            "MODEL_API_KEY": "sk-test",
            "MODEL_URL": "https://api.example.com/v1",
            "MODEL": "model-x",
        }

        client = LLMClient.from_env()

        self.assertEqual(client.api_key, "sk-test")
        self.assertEqual(client.base_url, "https://api.example.com/v1")
        self.assertEqual(client.model, "model-x")

    @patch("src.integrations.llm_client.dotenv_values")
    def test_from_env_raises_on_missing_values(self, mock_dotenv_values):
        mock_dotenv_values.return_value = {
            "MODEL_API_KEY": "sk-test",
            "MODEL_URL": "",
            "MODEL": "",
        }

        with self.assertRaises(ValueError) as ctx:
            LLMClient.from_env()

        self.assertIn("MODEL_URL", str(ctx.exception))
        self.assertIn("MODEL", str(ctx.exception))

    @patch("src.integrations.llm_client.dotenv_values")
    def test_from_env_raises_on_invalid_url(self, mock_dotenv_values):
        mock_dotenv_values.return_value = {
            "MODEL_API_KEY": "sk-test",
            "MODEL_URL": "api.example.com/v1",
            "MODEL": "model-x",
        }

        with self.assertRaises(ValueError) as ctx:
            LLMClient.from_env()

        self.assertIn("MODEL_URL must start with", str(ctx.exception))

    def test_build_chat_model_uses_langchain_openai(self):
        fake_module = types.SimpleNamespace(ChatOpenAI=_FakeChatOpenAI)
        client = LLMClient(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="model-x",
            timeout=11.5,
        )

        with patch.dict("sys.modules", {"langchain_openai": fake_module}):
            model = client.build_chat_model()

        self.assertEqual(model.kwargs["model"], "model-x")
        self.assertEqual(model.kwargs["api_key"], "sk-test")
        self.assertEqual(model.kwargs["base_url"], "https://api.example.com/v1")
        self.assertEqual(model.kwargs["timeout"], 11.5)

    def test_build_chat_model_is_cached(self):
        fake_module = types.SimpleNamespace(ChatOpenAI=_FakeChatOpenAI)
        client = LLMClient(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="model-x",
        )

        with patch.dict("sys.modules", {"langchain_openai": fake_module}):
            first = client.build_chat_model()
            second = client.build_chat_model()

        self.assertIs(first, second)

    def test_bind_tools_and_invoke_are_delegated(self):
        fake_module = types.SimpleNamespace(ChatOpenAI=_FakeChatOpenAI)
        client = LLMClient(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="model-x",
        )

        with patch.dict("sys.modules", {"langchain_openai": fake_module}):
            bound = client.bind_tools([])
            payload = client.invoke({"messages": []})

        self.assertIs(bound, client.build_chat_model())
        self.assertEqual(payload, {"ok": True})


if __name__ == "__main__":
    unittest.main()
