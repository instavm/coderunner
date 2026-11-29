"""web_read on a PDF and on an address the site never had."""
import pathlib
import unittest

import httpx

from coderunner.agent import reader

PDF = b"%PDF-1.4 fake bytes"


def site(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/fees.pdf":
        return httpx.Response(200, content=PDF, headers={"content-type": "application/pdf"})
    return httpx.Response(404, text="Not found", headers={"content-type": "text/html"})


class ReaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_pdf_is_read_through_the_pdf_reader_given(self):
        seen = []

        async def pages(path: pathlib.Path):
            seen.append(path.read_bytes())
            return ["Fresh passport, 36 pages: Rs 1,500", "", "Tatkaal: Rs 3,500"]

        [item] = await reader.read_many(["https://gov.example/fees.pdf"], transport=httpx.MockTransport(site),
                                        pdf_pages=pages)
        self.assertTrue(item["ok"], item)
        self.assertEqual(seen, [PDF])
        self.assertIn("--- page 1 ---\nFresh passport", item["content"])
        self.assertIn("--- page 3 ---\nTatkaal", item["content"])
        self.assertNotIn("--- page 2 ---", item["content"])

    async def test_without_a_pdf_reader_a_pdf_goes_to_the_browser_as_before(self):
        [item] = await reader.read_many(["https://gov.example/fees.pdf"], transport=httpx.MockTransport(site))
        self.assertFalse(item["ok"])
        self.assertTrue(item["needs_browser"])

    async def test_a_pdf_that_cannot_be_read_says_so(self):
        async def broken(path):
            raise RuntimeError("PDFs need macOS")
        [item] = await reader.read_many(["https://gov.example/fees.pdf"], transport=httpx.MockTransport(site),
                                        pdf_pages=broken)
        self.assertFalse(item["ok"])
        self.assertIn("Could not read the PDF", item["error"])

    async def test_a_missing_page_says_to_search_rather_than_guess(self):
        [item] = await reader.read_many(["https://gov.example/passport/fees-2027"],
                                        transport=httpx.MockTransport(site))
        self.assertFalse(item["ok"])
        self.assertIn("HTTP 404", item["error"])
        self.assertIn("instead of trying another guess", item["error"])
        self.assertFalse(item["needs_browser"])


if __name__ == "__main__":
    unittest.main()
