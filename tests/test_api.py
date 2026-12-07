import time

from fastapi.testclient import TestClient

from trailer_director.api import create_app


def test_api_roundtrip(cfg, demo_video):
    c = TestClient(create_app(cfg))
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/videos", json={"path": "/nope.mp4"}).status_code == 400
    vid = c.post("/videos", json={"path": str(demo_video)}).json()["video_id"]
    assert c.get(f"/videos/{vid}/results").status_code == 409
    assert c.post(f"/videos/{vid}/process").json()["started"] is True
    for _ in range(120):
        s = c.get(f"/videos/{vid}/status").json()
        if not s["running"]:
            break
        time.sleep(1)
    assert s["error"] is None and s["stages"]["validate"] == {"COMPLETED": 1}
    r = c.get(f"/videos/{vid}/results").json()
    assert r["validation"]["passed"]
    assert c.get(r["trailer_url"]).headers["content-type"] == "video/mp4"
    assert c.post("/segments/nope/retry").status_code == 404
