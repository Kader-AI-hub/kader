"""
Unit tests for the web tools functionality.

The tools pick their backend from the environment on every call, so the
Ollama tests below first make sure no real ``TAVILY_API_KEY`` can leak in
from the developer's shell or from CI.
"""

from unittest.mock import Mock, patch

import pytest

from kader.tools.web import (
    WebFetchTool,
    WebSearchTool,
    _tavily_api_key,
    get_web_tools,
)


@pytest.fixture(autouse=True)
def _no_leaked_tavily_key(monkeypatch):
    """Remove any TAVILY_API_KEY inherited from the environment.

    Without this a developer or CI runner exporting the key would silently
    route every Ollama-path assertion through Tavily instead. Tests that
    want the Tavily backend set the key themselves.
    """
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


class TestWebSearchTool:
    """Test cases for WebSearchTool."""

    def test_initialization(self):
        """Test WebSearchTool initialization."""
        tool = WebSearchTool()

        assert tool.name == "web_search"
        assert "Search the web for information" in tool.description
        assert tool.schema.category == "web"

        # Check parameters
        params = {param.name: param for param in tool.schema.parameters}
        assert "query" in params
        assert "limit" in params
        assert params["query"].type == "string"
        assert params["limit"].type == "integer"
        assert params["limit"].default == 5

    @patch("kader.tools.web.ollama")
    def test_execute_success(self, mock_ollama):
        """Test successful web search execution."""
        # Mock the ollama.web_search function
        mock_result = Mock()
        mock_result.results = [
            {
                "title": "Test Result 1",
                "url": "http://example1.com",
                "content": "Content 1",
            },
            {
                "title": "Test Result 2",
                "url": "http://example2.com",
                "content": "Content 2",
            },
        ]
        mock_ollama.web_search.return_value = mock_result

        tool = WebSearchTool()
        result = tool.execute("test query", limit=2)

        # Verify the ollama function was called correctly
        mock_ollama.web_search.assert_called_once_with(query="test query")

        # Verify the result
        assert len(result) == 2
        assert result[0]["title"] == "Test Result 1"
        assert result[1]["url"] == "http://example2.com"

    @patch("kader.tools.web.ollama")
    def test_execute_dict_response(self, mock_ollama):
        """Test web search with dictionary response."""
        mock_ollama.web_search.return_value = {
            "results": [
                {
                    "title": "Dict Result",
                    "url": "http://dict.com",
                    "content": "Dict content",
                }
            ]
        }

        tool = WebSearchTool()
        result = tool.execute("dict query")

        assert len(result) == 1
        assert result[0]["title"] == "Dict Result"

    @patch("kader.tools.web.ollama")
    def test_execute_list_response(self, mock_ollama):
        """Test web search with list response."""
        mock_ollama.web_search.return_value = [
            {
                "title": "List Result",
                "url": "http://list.com",
                "content": "List content",
            }
        ]

        tool = WebSearchTool()
        result = tool.execute("list query")

        assert len(result) == 1
        assert result[0]["title"] == "List Result"

    @patch("kader.tools.web.ollama")
    def test_execute_limit_results(self, mock_ollama):
        """Test limiting the number of results."""
        mock_ollama.web_search.return_value = {
            "results": [
                {
                    "title": f"Result {i}",
                    "url": f"http://example{i}.com",
                    "content": f"Content {i}",
                }
                for i in range(10)
            ]
        }

        tool = WebSearchTool()
        result = tool.execute("test query", limit=3)

        assert len(result) == 3
        assert result[0]["title"] == "Result 0"
        assert result[2]["title"] == "Result 2"

    @patch("kader.tools.web.ollama")
    def test_execute_no_web_search_function(self, mock_ollama):
        """Test when ollama.web_search is not available."""
        # Remove the web_search attribute to simulate it not being available
        del mock_ollama.web_search

        tool = WebSearchTool()

        with pytest.raises(
            NotImplementedError, match="ollama.web_search is not available"
        ):
            tool.execute("test query")

    @patch("kader.tools.web.ollama")
    def test_execute_error_handling(self, mock_ollama):
        """Test error handling in web search."""
        mock_ollama.web_search.side_effect = Exception("API Error")

        tool = WebSearchTool()

        with pytest.raises(RuntimeError, match="Web search failed"):
            tool.execute("test query")

    @patch("kader.tools.web.ollama")
    @pytest.mark.asyncio
    async def test_aexecute(self, mock_ollama):
        """Test asynchronous web search execution."""
        mock_result = Mock()
        mock_result.results = [
            {
                "title": "Async Result",
                "url": "http://async.com",
                "content": "Async content",
            }
        ]
        mock_ollama.web_search.return_value = mock_result

        tool = WebSearchTool()
        result = await tool.aexecute("async query")

        assert len(result) == 1
        assert result[0]["title"] == "Async Result"


class TestWebFetchTool:
    """Test cases for WebFetchTool."""

    def test_initialization(self):
        """Test WebFetchTool initialization."""
        tool = WebFetchTool()

        assert tool.name == "web_fetch"
        assert "Fetch and extract readable text content from a URL" in tool.description
        assert tool.schema.category == "web"

        # Check parameters
        params = {param.name: param for param in tool.schema.parameters}
        assert "url" in params
        assert params["url"].type == "string"
        assert params["url"].required is True

    @patch("kader.tools.web.ollama")
    def test_execute_success(self, mock_ollama):
        """Test successful web fetch execution."""
        mock_ollama.web_fetch.return_value = {"content": "Fetched web page content"}

        tool = WebFetchTool()
        result = tool.execute("http://example.com")

        # Verify the ollama function was called correctly
        mock_ollama.web_fetch.assert_called_once_with(url="http://example.com")

        # Verify the result
        assert result == "Fetched web page content"

    @patch("kader.tools.web.ollama")
    def test_execute_string_response(self, mock_ollama):
        """Test web fetch with string response."""
        mock_ollama.web_fetch.return_value = "Direct string content"

        tool = WebFetchTool()
        result = tool.execute("http://example.com")

        assert result == "Direct string content"

    @patch("kader.tools.web.ollama")
    def test_execute_no_web_fetch_function(self, mock_ollama):
        """Test when ollama.web_fetch is not available."""
        # Remove the web_fetch attribute to simulate it not being available
        del mock_ollama.web_fetch

        tool = WebFetchTool()

        with pytest.raises(
            NotImplementedError, match="ollama.web_fetch is not available"
        ):
            tool.execute("http://example.com")

    @patch("kader.tools.web.ollama")
    def test_execute_error_handling(self, mock_ollama):
        """Test error handling in web fetch."""
        mock_ollama.web_fetch.side_effect = Exception("Fetch Error")

        tool = WebFetchTool()

        with pytest.raises(RuntimeError, match="Web fetch failed"):
            tool.execute("http://example.com")

    @patch("kader.tools.web.ollama")
    @pytest.mark.asyncio
    async def test_aexecute(self, mock_ollama):
        """Test asynchronous web fetch execution."""
        mock_ollama.web_fetch.return_value = {"content": "Async fetch content"}

        tool = WebFetchTool()
        result = await tool.aexecute("http://async.com")

        assert result == "Async fetch content"


class TestGetWebTools:
    """Test cases for get_web_tools function."""

    def test_get_web_tools(self):
        """Test getting all web tools."""
        tools = get_web_tools()

        assert len(tools) == 2
        tool_names = [tool.name for tool in tools]
        assert "web_search" in tool_names
        assert "web_fetch" in tool_names

        # Verify they are the correct types
        search_tool = next(tool for tool in tools if tool.name == "web_search")
        fetch_tool = next(tool for tool in tools if tool.name == "web_fetch")

        assert isinstance(search_tool, WebSearchTool)
        assert isinstance(fetch_tool, WebFetchTool)


# ── Backend selection ─────────────────────────────────────────────────


class TestTavilyKeyResolution:
    """Tests for how the backend key is read from the environment."""

    def test_missing_key_means_no_tavily(self):
        assert _tavily_api_key() is None

    def test_empty_key_counts_as_unset(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "")

        assert _tavily_api_key() is None

    def test_blank_key_counts_as_unset(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "   ")

        assert _tavily_api_key() is None

    def test_key_is_stripped(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "  tvly-test-key  ")

        assert _tavily_api_key() == "tvly-test-key"


# ── Tavily backend ────────────────────────────────────────────────────


class TestWebSearchTavily:
    """Tests for the Tavily search backend."""

    @staticmethod
    def _response(count: int = 3) -> dict:
        """A Tavily-shaped search response, extras included on purpose."""
        return {
            "query": "test query",
            "results": [
                {
                    "title": f"Result {i}",
                    "url": f"https://example{i}.com",
                    "content": f"Content {i}",
                    # These must never reach the agent's context window.
                    "score": 0.9 - i * 0.1,
                    "favicon": "https://example.com/favicon.ico",
                    "raw_content": "<html>full page</html>",
                }
                for i in range(count)
            ],
            "response_time": 0.42,
        }

    @patch("kader.tools.web.ollama")
    @patch("kader.tools.web.TavilyClient")
    def test_key_selects_tavily_and_skips_ollama(
        self, mock_tavily, mock_ollama, monkeypatch
    ):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.return_value = self._response()

        result = WebSearchTool().execute("test query")

        assert len(result) == 3
        mock_tavily.assert_called_once_with(api_key="tvly-test-key")
        mock_tavily.return_value.search.assert_called_once_with(
            query="test query",
            max_results=5,
            search_depth="basic",
            topic="general",
        )
        mock_ollama.web_search.assert_not_called()

    @patch("kader.tools.web.TavilyClient")
    def test_results_keep_only_the_ollama_shape(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.return_value = self._response(1)

        result = WebSearchTool().execute("test query")

        assert result == [
            {
                "title": "Result 0",
                "url": "https://example0.com",
                "content": "Content 0",
            }
        ]

    @patch("kader.tools.web.TavilyClient")
    def test_limit_truncates_results(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.return_value = self._response(10)

        result = WebSearchTool().execute("test query", limit=3)

        assert len(result) == 3
        assert mock_tavily.return_value.search.call_args.kwargs["max_results"] == 3

    @patch("kader.tools.web.TavilyClient")
    def test_limit_above_tavily_maximum_is_clamped(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.return_value = self._response(1)

        WebSearchTool().execute("test query", limit=50)

        assert mock_tavily.return_value.search.call_args.kwargs["max_results"] == 20

    @patch("kader.tools.web.TavilyClient")
    def test_api_failure_raises_loudly(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.side_effect = Exception("invalid api key")

        with pytest.raises(RuntimeError, match="Web search failed"):
            WebSearchTool().execute("test query")

    @patch("kader.tools.web.TavilyClient")
    def test_api_failure_names_the_backend(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.side_effect = Exception("quota exceeded")

        with pytest.raises(RuntimeError, match="tavily"):
            WebSearchTool().execute("test query")

    def test_missing_sdk_raises_import_error(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        monkeypatch.setattr("kader.tools.web.TavilyClient", None)

        with pytest.raises(ImportError, match="tavily-python"):
            WebSearchTool().execute("test query")

    @patch("kader.tools.web.ollama")
    @patch("kader.tools.web.TavilyClient")
    async def test_aexecute_runs_on_tavily(self, mock_tavily, mock_ollama, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.search.return_value = self._response(1)

        result = await WebSearchTool().aexecute("test query")

        assert len(result) == 1
        mock_ollama.web_search.assert_not_called()

    @patch("kader.tools.web.ollama")
    @patch("kader.tools.web.TavilyClient")
    def test_empty_key_falls_back_to_ollama(
        self, mock_tavily, mock_ollama, monkeypatch
    ):
        monkeypatch.setenv("TAVILY_API_KEY", "")
        mock_ollama.web_search.return_value = {"results": [{"title": "Ollama result"}]}

        result = WebSearchTool().execute("test query")

        assert result[0]["title"] == "Ollama result"
        mock_tavily.assert_not_called()


class TestWebFetchTavily:
    """Tests for the Tavily extract backend."""

    @patch("kader.tools.web.TavilyClient")
    def test_returns_raw_content(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.extract.return_value = {
            "results": [{"url": "https://example.com", "raw_content": "page text"}],
            "failed_results": [],
        }

        result = WebFetchTool().execute("https://example.com")

        assert result == "page text"
        mock_tavily.return_value.extract.assert_called_once_with(
            urls=["https://example.com"]
        )

    @patch("kader.tools.web.TavilyClient")
    def test_failed_result_raises_with_tavily_reason(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.extract.return_value = {
            "results": [],
            "failed_results": [
                {"url": "https://blocked.example", "error": "URL is not reachable"}
            ],
        }

        with pytest.raises(RuntimeError, match="URL is not reachable"):
            WebFetchTool().execute("https://blocked.example")

    @patch("kader.tools.web.TavilyClient")
    def test_empty_response_raises_with_a_reason(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.extract.return_value = {
            "results": [],
            "failed_results": [],
        }

        with pytest.raises(RuntimeError, match="no content was returned"):
            WebFetchTool().execute("https://example.com")

    @patch("kader.tools.web.TavilyClient")
    def test_extract_error_raises_loudly(self, mock_tavily, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")
        mock_tavily.return_value.extract.side_effect = Exception("boom")

        with pytest.raises(RuntimeError, match="Web fetch failed"):
            WebFetchTool().execute("https://example.com")

    @patch("kader.tools.web.ollama")
    @patch("kader.tools.web.TavilyClient")
    def test_blank_key_falls_back_to_ollama(
        self, mock_tavily, mock_ollama, monkeypatch
    ):
        monkeypatch.setenv("TAVILY_API_KEY", "   ")
        mock_ollama.web_fetch.return_value = {"content": "from ollama"}

        assert WebFetchTool().execute("https://example.com") == "from ollama"
        mock_tavily.assert_not_called()
