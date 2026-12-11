import base64
import io
import json
import unittest

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from app import ENDPOINT, MODEL, Settings, create_app


class AppTest(unittest.TestCase):
    def offline_client(self):
        def blocked(_):
            self.fail("offline call must not use a network transport")
        return TestClient(create_app(Settings(), httpx.MockTransport(blocked)))

    def test_health_and_offline_modes(self):
        with self.offline_client() as client:
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            for name, curves in (("gradient", "absent"), ("rib-pattern", "present")):
                request = {"fixture": name}
                response = client.post("/v1/analyze", json=request)
                self.assertEqual(response.status_code, 200)
                row = response.json()
                self.assertEqual(row, client.post("/v1/analyze", json=request).json())
                self.assertEqual(row["provider"], "offline")
                self.assertEqual(row["features"]["curved_lines"], curves)
                self.assertEqual((row["width"], row["height"]), (256, 256))
                self.assertIn("Not a medical device", row["disclaimer"])

    def test_preview_preprocessing(self):
        with self.offline_client() as client:
            result = client.get("/v1/fixtures/rib-pattern.png")
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers["content-type"], "image/png")
            with Image.open(io.BytesIO(result.content)) as image:
                self.assertEqual((image.mode, image.size), ("L", (256, 256)))
                self.assertEqual(image.getpixel((128, 10)), 0)
                self.assertGreater(image.getpixel((128, 128)), 0)

    def test_untrusted_input_is_rejected(self):
        with self.offline_client() as client:
            for request in ({"fixture": "real"}, {"url": "https://example.invalid"}, {"image": "anything"}):
                self.assertEqual(client.post("/v1/analyze", json=request).status_code, 422)
            self.assertEqual(client.get("/v1/fixtures/private.png").status_code, 422)

    def test_double_opt_in(self):
        with self.offline_client() as client:
            self.assertEqual(client.post("/v1/analyze", json={"provider": "sambanova"}).status_code, 403)
            self.assertEqual(client.post("/v1/analyze", json={"provider": "sambanova", "allow_external": True}).status_code, 503)

    def test_cloud_payload_and_structured_output(self):
        features = {"curved_lines": "present", "central_bar": "present", "lighting": "uncertain"}

        def handler(request):
            self.assertEqual(str(request.url), ENDPOINT)
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], MODEL)
            content = body["messages"][0]["content"]
            self.assertEqual(content[1]["type"], "image_url")
            expected = "data:image/png;base64,"
            url = content[1]["image_url"]["url"]
            self.assertTrue(url.startswith(expected))
            with Image.open(io.BytesIO(base64.b64decode(url[len(expected):]))) as image:
                self.assertEqual((image.mode, image.size), ("RGB", (256, 256)))
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(features)}}]})

        with TestClient(create_app(Settings(True, "test-key"), httpx.MockTransport(handler))) as client:
            response = client.post("/v1/analyze", json={"provider": "sambanova", "allow_external": True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["features"], features)
            self.assertEqual(response.json()["provider"], "sambanova")

    def test_bad_output_has_no_provider_detail(self):
        def malformed(_):
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"notes":"private"}'}}]})
        with TestClient(create_app(Settings(True, "test-key"), httpx.MockTransport(malformed))) as client:
            response = client.post("/v1/analyze", json={"provider": "sambanova", "allow_external": True})
            self.assertEqual(response.status_code, 502)
            self.assertNotIn("private", response.text)

    def test_timeout(self):
        def timeout(request):
            raise httpx.ReadTimeout("fake timeout", request=request)
        with TestClient(create_app(Settings(True, "test-key"), httpx.MockTransport(timeout))) as client:
            response = client.post("/v1/analyze", json={"provider": "sambanova", "allow_external": True})
            self.assertEqual(response.status_code, 504)


if __name__ == "__main__":
    unittest.main()
