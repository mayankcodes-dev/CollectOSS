# SPDX-License-Identifier: MIT
import logging
from unittest.mock import Mock, patch

import httpx
import pytest

from collectoss.tasks.gitlab.gitlab_api_handler import (
    GitlabApiHandler,
    GitlabApiResult,
    add_query_params,
    clean_url,
    get_url_page_number,
    hit_api,
)

TEST_URL = "https://gitlab.example.com/api/v4/projects/1/issues"


def make_response(status_code=200, json_body=None, headers=None, url=TEST_URL):
    """Build an in-memory httpx.Response with optional JSON body and headers."""
    req = httpx.Request("GET", url)
    kwargs = {"headers": headers or {}, "request": req}
    if json_body is not None:
        kwargs["json"] = json_body
    return httpx.Response(status_code, **kwargs)


def make_handler():
    """Create a GitlabApiHandler with mocked key manager and logger."""
    return GitlabApiHandler(Mock(), logging.getLogger("test_gitlab_api_handler"))


@pytest.mark.unit
class TestGitlabUrlHelpers:
    """Unit tests for URL query parameter helpers used by GitlabApiHandler."""

    def test_clean_url_removes_selected_keys_and_preserves_others(self):
        """Removes requested pagination params while retaining unrelated and blank params.

        If this fails, stale page/per_page parameters or filters could leak into API requests.
        """
        url = f"{TEST_URL}?state=opened&page=3&per_page=20&search="

        cleaned = clean_url(url, ["page", "per_page"])

        assert cleaned == f"{TEST_URL}?state=opened&search="

    def test_add_query_params_preserves_existing_and_adds_new(self):
        """Adds new query parameters without dropping existing ones.

        If this fails, pagination parameters could overwrite filters on GitLab API calls.
        """
        url = f"{TEST_URL}?state=opened"

        updated = add_query_params(url, {"per_page": 100, "page": 2})

        assert updated == f"{TEST_URL}?state=opened&per_page=100&page=2"

    @pytest.mark.parametrize(
        "url,expected",
        [
            (f"{TEST_URL}?page=4&per_page=100", 4),
            (f"{TEST_URL}?per_page=100", 1),
            (TEST_URL, 1),
        ],
    )
    def test_get_url_page_number(self, url, expected):
        """Parses the integer page param and defaults to page 1 when missing.

        If this fails, iter_pages() could log or emit wrong page numbers during pagination.
        """
        assert get_url_page_number(url) == expected


@pytest.mark.unit
class TestHitApi:
    """Unit tests for the GitLab hit_api HTTP wrapper and exception retries."""

    def test_hit_api_returns_response_with_expected_request_args(self):
        """Forwards method, url, auth, timeout, and follow_redirects=True to httpx.Client.

        If this fails, GitLab requests could drop authentication, timeouts, or redirects.
        """
        key_manager = Mock()
        logger = logging.getLogger("test_hit_api")
        expected = make_response(200, json_body=[])

        with patch("collectoss.tasks.gitlab.gitlab_api_handler.httpx.Client") as mock_client:
            client_instance = mock_client.return_value.__enter__.return_value
            client_instance.request.return_value = expected

            result = hit_api(key_manager, TEST_URL, logger, timeout=15, method="HEAD")

        assert result is expected
        client_instance.request.assert_called_once_with(
            method="HEAD",
            url=TEST_URL,
            auth=key_manager,
            timeout=15,
            follow_redirects=True,
        )

    @pytest.mark.parametrize(
        "exc,expected_sleep",
        [
            (TimeoutError("timed out"), 10),
            (httpx.ReadTimeout("read timed out"), 10),
            (httpx.ConnectError("connection reset"), 10),
            (httpx.RemoteProtocolError("bad response"), 15),
        ],
    )
    def test_hit_api_returns_none_and_sleeps_on_transport_errors(self, exc, expected_sleep):
        """Returns None after sleeping on timeout, network, or protocol errors.

        If this fails, transient GitLab network failures could crash collection instead of retrying.
        """
        logger = logging.getLogger("test_hit_api_errors")

        with patch("collectoss.tasks.gitlab.gitlab_api_handler.httpx.Client") as mock_client, patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.time.sleep"
        ) as mock_sleep:
            client_instance = mock_client.return_value.__enter__.return_value
            client_instance.request.side_effect = exc

            result = hit_api(Mock(), TEST_URL, logger, timeout=10)

        assert result is None
        mock_sleep.assert_called_once_with(expected_sleep)


@pytest.mark.unit
class TestGitlabApiHandler:
    """Unit tests for GitlabApiHandler retry, status-code, and pagination logic."""

    def test_retrieve_data_returns_parsed_json_on_200(self):
        """Parses and returns JSON body with GitlabApiResult.SUCCESS on HTTP 200.

        If this fails, valid GitLab API pages would not be yielded to task collectors.
        """
        handler = make_handler()
        payload = [{"id": 1}, {"id": 2}]
        response = make_response(200, json_body=payload)

        with patch("collectoss.tasks.gitlab.gitlab_api_handler.hit_api", return_value=response):
            data, resp, result = handler.retrieve_data(TEST_URL)

        assert data == payload
        assert resp is response
        assert result == GitlabApiResult.SUCCESS

    def test_retrieve_data_handles_204_and_404(self):
        """Returns an empty list with SUCCESS for 204 and NOT_FOUND for 404.

        If this fails, empty or missing GitLab endpoints could retry needlessly or crash callers.
        """
        handler = make_handler()
        resp_204 = make_response(204)
        resp_404 = make_response(404)

        with patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.hit_api",
            side_effect=[resp_204, resp_404],
        ):
            assert handler.retrieve_data(TEST_URL) == ([], resp_204, GitlabApiResult.SUCCESS)
            assert handler.retrieve_data(TEST_URL) == ([], resp_404, GitlabApiResult.NOT_FOUND)

    def test_retrieve_data_retries_after_500(self):
        """Retries after HTTP 500 and returns data once a subsequent attempt succeeds.

        If this fails, a transient GitLab 500 response would abort page collection.
        """
        handler = make_handler()
        resp_500 = make_response(500, json_body={"message": "server error"})
        resp_200 = make_response(200, json_body=[{"id": 7}])

        with patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.hit_api",
            side_effect=[resp_500, resp_200],
        ) as mock_hit:
            data, resp, result = handler.retrieve_data(TEST_URL)

        assert data == [{"id": 7}]
        assert resp is resp_200
        assert result == GitlabApiResult.SUCCESS
        assert mock_hit.call_count == 2

    @pytest.mark.parametrize(
        "reset_offset,expected_sleep",
        [
            (30, 30),
            (-5, 0),
        ],
    )
    def test_retrieve_data_sleeps_on_429_and_clamps_negative_wait(self, reset_offset, expected_sleep):
        """Sleeps until ratelimit-reset on HTTP 429 and clamps negative deltas to zero.

        If this fails, rate-limit resets in the past could raise ValueError in time.sleep.
        """
        handler = make_handler()
        now = 1_000_000
        resp_429 = make_response(429, headers={"ratelimit-reset": str(now + reset_offset)})
        resp_200 = make_response(200, json_body=[{"id": 1}])

        with patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.hit_api",
            side_effect=[resp_429, resp_200],
        ), patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.time.time",
            return_value=now,
        ), patch(
            "collectoss.tasks.gitlab.gitlab_api_handler.time.sleep"
        ) as mock_sleep:
            data, _, result = handler.retrieve_data(TEST_URL)

        assert data == [{"id": 1}]
        assert result == GitlabApiResult.SUCCESS
        mock_sleep.assert_called_once_with(expected_sleep)

    def test_retrieve_data_returns_no_more_attempts_after_repeated_failures(self):
        """Returns (None, None, NO_MORE_ATTEMPTS) after exhausting the retry loop.

        If this fails, persistent 500 responses could loop forever instead of failing cleanly.
        """
        handler = make_handler()
        resp_500 = make_response(500, json_body={"message": "boom"})

        with patch("collectoss.tasks.gitlab.gitlab_api_handler.hit_api", return_value=resp_500):
            data, resp, result = handler.retrieve_data(TEST_URL)

        assert (data, resp, result) == (None, None, GitlabApiResult.NO_MORE_ATTEMPTS)

    def test_get_num_pages_resets_pagination_params_and_defaults_to_one(self):
        """Replaces stale page/per_page params with per_page=100 and returns 1 without Link last.

        If this fails, single-page endpoints or stale query params could miscompute page counts.
        """
        handler = make_handler()
        response = make_response(200)

        with patch.object(handler, "hit_api", return_value=response) as mock_hit:
            num_pages = handler.get_num_pages(f"{TEST_URL}?state=opened&page=5&per_page=10")

        assert num_pages == 1
        mock_hit.assert_called_once_with(
            url=f"{TEST_URL}?state=opened&per_page=100",
            timeout=5,
            method="HEAD",
        )

    @pytest.mark.parametrize(
        "link_header,expected",
        [
            (f'<{TEST_URL}?per_page=100&page=4>; rel="last"', 4),
            (f'<{TEST_URL}?per_page=100>; rel="last"', None),
            (f'<{TEST_URL}?per_page=100&page=abc>; rel="last"', None),
        ],
    )
    def test_get_num_pages_parses_last_link_header(self, link_header, expected):
        """Extracts the page count from the Link rel=last header, returning None if malformed.

        If this fails, get_length() could raise KeyError/ValueError or fetch the wrong last page.
        """
        handler = make_handler()
        response = make_response(200, headers={"Link": link_header})

        with patch.object(handler, "hit_api", return_value=response):
            assert handler.get_num_pages(TEST_URL) == expected

    def test_get_length_calculates_total_and_handles_failure(self):
        """Computes (num_pages - 1) * 100 + len(last_page) on success and returns 0 on failure.

        If this fails, callers checking GitLab collection size would receive wrong counts.
        """
        handler = make_handler()

        with patch.object(handler, "get_num_pages", return_value=3), patch.object(
            handler,
            "retrieve_data",
            return_value=([{"id": 1}, {"id": 2}], make_response(200), GitlabApiResult.SUCCESS),
        ) as mock_retrieve:
            assert handler.get_length(TEST_URL) == 202
            mock_retrieve.assert_called_once_with(f"{TEST_URL}?page=3")

        with patch.object(handler, "get_num_pages", return_value=3), patch.object(
            handler,
            "retrieve_data",
            return_value=(None, None, GitlabApiResult.NO_MORE_ATTEMPTS),
        ):
            assert handler.get_length(TEST_URL) == 0

    def test_iter_follows_next_links_and_handles_initial_failure(self):
        """Yields items across Link rel=next pages and yields None if the first page fails.

        If this fails, multi-page GitLab collections could truncate after page 1 or crash on error.
        """
        handler = make_handler()
        page2_url = f"{TEST_URL}?per_page=100&page=2"
        resp_p1 = make_response(
            200,
            json_body=[{"id": 1}, {"id": 2}],
            headers={"Link": f'<{page2_url}>; rel="next"'},
        )
        resp_p2 = make_response(200, json_body=[{"id": 3}])

        with patch.object(
            handler,
            "retrieve_data",
            side_effect=[
                ([{"id": 1}, {"id": 2}], resp_p1, GitlabApiResult.SUCCESS),
                ([{"id": 3}], resp_p2, GitlabApiResult.SUCCESS),
            ],
        ) as mock_retrieve:
            assert list(handler.iter(TEST_URL)) == [{"id": 1}, {"id": 2}, {"id": 3}]
            assert [c.args[0] for c in mock_retrieve.call_args_list] == [
                f"{TEST_URL}?per_page=100",
                page2_url,
            ]

        with patch.object(
            handler,
            "retrieve_data",
            return_value=(None, None, GitlabApiResult.NO_MORE_ATTEMPTS),
        ):
            assert list(handler.iter(TEST_URL)) == [None]

    def test_iter_pages_yields_pages_with_numbers_and_handles_initial_failure(self):
        """Yields (data_list, page_number) tuples across pages and (None, None) on initial error.

        If this fails, page-aware GitLab collectors could lose track of page numbers or skip page 2.
        """
        handler = make_handler()
        page2_url = f"{TEST_URL}?per_page=100&page=2"
        resp_p1 = make_response(
            200,
            json_body=[{"id": 1}],
            headers={"Link": f'<{page2_url}>; rel="next"'},
        )
        resp_p2 = make_response(200, json_body=[{"id": 2}])

        with patch.object(
            handler,
            "retrieve_data",
            side_effect=[
                ([{"id": 1}], resp_p1, GitlabApiResult.SUCCESS),
                ([{"id": 2}], resp_p2, GitlabApiResult.SUCCESS),
            ],
        ):
            assert list(handler.iter_pages(TEST_URL)) == [([{"id": 1}], 1), ([{"id": 2}], 2)]

        with patch.object(
            handler,
            "retrieve_data",
            return_value=(None, None, GitlabApiResult.NO_MORE_ATTEMPTS),
        ):
            assert list(handler.iter_pages(TEST_URL)) == [(None, None)]
