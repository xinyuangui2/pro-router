"""Tests for the public API: features, verifier, calibration, router, CLI."""
import json
import math

import numpy as np
import pytest

from prorouter import Endpoint, Router, Verifier, calibrate, features
from prorouter.cli import _demo_backends, _fake_logprobs, main


def _trace(T, conf, seed=0):
    rng = np.random.default_rng(seed)
    return features.from_openai(_fake_logprobs(T, conf, rng))


def test_features_from_token_logprobs():
    f = features.from_token_logprobs([math.log(0.5), math.log(0.25)],
                                     [[math.log(0.5), math.log(0.5)],
                                      [math.log(0.75)]])
    assert f.shape == (2, 4)
    assert f[0, 0] == pytest.approx(math.log(0.5))
    assert f[0, 1] == pytest.approx(0.5)
    assert f[0, 2] == pytest.approx(-math.log(2))
    assert f[0, 3] == pytest.approx(0.5) and f[1, 3] == pytest.approx(1.0)
    # The chosen token is missing from the alternatives, so it is added.
    assert f[1, 1] == pytest.approx(0.75)
    p = np.array([0.75, 0.25])
    assert f[1, 2] == pytest.approx(float((p * np.log(p)).sum()))


def test_features_openai_formats_agree():
    chat = _fake_logprobs(5, 0.9, np.random.default_rng(1))
    legacy = {"token_logprobs": [t["logprob"] for t in chat["content"]],
              "top_logprobs": [{a["token"]: a["logprob"] for a in t["top_logprobs"]}
                               for t in chat["content"]]}
    a = features.from_openai({"choices": [{"logprobs": chat}]})
    b = features.from_openai(legacy)
    np.testing.assert_allclose(a, b, rtol=1e-6)

    class Obj:
        def __init__(self, **kw):
            self.__dict__.update(kw)
    sdk = Obj(choices=[Obj(logprobs=Obj(content=[
        Obj(logprob=t["logprob"],
            top_logprobs=[Obj(logprob=x["logprob"]) for x in t["top_logprobs"]])
        for t in chat["content"]]))])
    np.testing.assert_allclose(features.from_openai(sdk), a, rtol=1e-6)


def test_features_missing_logprobs():
    with pytest.raises(ValueError):
        features.from_openai({"choices": [{"message": {"content": "hi"}}]})


def test_verifier_pretrained():
    v = Verifier.from_pretrained()
    assert v.n_parameters == 67329
    assert 0.0 < v.threshold < 1.0
    assert v.score(np.zeros((0, 4))) == 0.0
    assert v.score(_trace(8, 0.999)) > v.score(_trace(8, 0.35))
    assert v.threshold_for("chartqa") != v.threshold_for("unknown-source")


def test_verifier_matches_torch():
    torch = pytest.importorskip("torch")
    from prorouter.train import to_torch
    v = Verifier.from_pretrained()
    model = to_torch(v)
    rng = np.random.default_rng(0)
    for T in (1, 7, 64, 300):
        x = rng.normal(size=(T, 4)).astype(np.float32)
        with torch.inference_mode():
            want = float(torch.sigmoid(model(torch.from_numpy(x)[None], torch.tensor([T]))))
        assert v.score(x) == pytest.approx(want, abs=1e-5)


def test_verifier_save_load(tmp_path):
    v = Verifier.from_pretrained()
    v.threshold = 0.42
    v.save(tmp_path / "v.npz")
    w = Verifier.load(tmp_path / "v.npz")
    x = _trace(12, 0.8)
    assert w.threshold == 0.42 and w.score(x) == v.score(x)
    assert w.source_thresholds == v.source_thresholds


def test_verifier_long_answer_truncates():
    v = Verifier.from_pretrained()
    with pytest.warns(UserWarning):
        s = v.score(np.tile(_trace(8, 0.9), (200, 1)))
    assert 0.0 <= s <= 1.0


def test_calibrate():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    labels = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    t = calibrate.threshold_for_ship_rate(scores, 0.5)
    assert (scores >= t).mean() == pytest.approx(0.5, abs=0.11)
    t = calibrate.threshold_for_accuracy(scores, labels, 1.0, min_shipped=2)
    assert t == pytest.approx(0.6)
    t = calibrate.threshold_for_accuracy(scores, labels, 0.8, min_shipped=2)
    assert t == pytest.approx(0.4)
    assert calibrate.threshold_for_accuracy(scores, 1 - labels, 0.99, min_shipped=2) > 0.9
    assert calibrate.threshold_for_loss(scores, labels, 0.1) == pytest.approx(0.4)
    assert calibrate.auroc(scores, labels) == pytest.approx(24 / 25)
    assert calibrate.auroc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    rep = calibrate.report(scores, labels, 0.6)
    assert rep["ship_rate"] == pytest.approx(0.4) and rep["accuracy_shipped"] == 1.0


def test_router_ships_and_escalates():
    small, large = _demo_backends()
    calls = {"large": 0}

    def counted_large(messages, **params):
        calls["large"] += 1
        return large(messages, **params)

    router = Router(small=small, large=counted_large)
    easy = router.chat([{"role": "user", "content": "What is the capital of France?"}])
    hard = router.chat([{"role": "user", "content": "What is the 20th prime number?"}])
    assert (easy.tier, easy.text, easy.escalated) == ("small", "Paris", False)
    assert (hard.tier, hard.text) == ("large", "71")
    assert hard.small_response is not None and hard.score < hard.threshold
    assert calls["large"] == 1
    assert router.stats == {"requests": 2, "shipped": 1, "escalated": 1, "direct": 0}

    assert Router(small, large, threshold=0.0).chat(
        [{"role": "user", "content": "What is the 20th prime number?"}]).tier == "small"
    assert Router(small, large, threshold=1.01).chat(
        [{"role": "user", "content": "What is the capital of France?"}]).tier == "large"


def test_router_requests_logprobs_and_prescorer():
    seen = {}
    small, large = _demo_backends()

    def spy(messages, **params):
        seen.update(params)
        return small(messages, **params)

    class Never:
        def score(self, prompt, n_images=0):
            return 0.0

    q = [{"role": "user", "content": "What is the capital of France?"}]
    Router(spy, large).chat(q, max_tokens=7)
    assert seen == {"logprobs": True, "top_logprobs": 20, "max_tokens": 7}
    r = Router(spy, large, prescorer=Never(), direct_below=0.5).chat(q)
    assert r.tier == "large" and r.score is None and r.prescore == 0.0


def test_router_async():
    import asyncio
    small, large = _demo_backends()
    r = asyncio.run(Router(small, large).achat(
        [{"role": "user", "content": "What is 17 * 23?"}]))
    assert r.text == "391"


def test_endpoint_http():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    got = {}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got["path"] = self.path
            got["auth"] = self.headers.get("Authorization")
            got["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ep = Endpoint(f"http://127.0.0.1:{srv.server_port}/v1/", "m", api_key="k")
        resp = ep([{"role": "user", "content": "hi"}], max_tokens=3)
    finally:
        srv.shutdown()
    assert resp["choices"][0]["message"]["content"] == "ok"
    assert got["path"] == "/v1/chat/completions" and got["auth"] == "Bearer k"
    assert got["body"]["model"] == "m" and got["body"]["max_tokens"] == 3


def test_cli_demo_and_score(tmp_path, capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "ship" in out and "escalate" in out
    f = tmp_path / "resp.json"
    f.write_text(json.dumps({"choices": [{"logprobs": _fake_logprobs(
        6, 0.99, np.random.default_rng(0))}]}))
    assert main(["score", str(f)]) == 0
    assert 0.5 < float(capsys.readouterr().out) <= 1.0


def test_train_and_cli(tmp_path, capsys):
    pytest.importorskip("torch")
    from prorouter.train import fit, save_torch_checkpoint
    rng = np.random.default_rng(0)
    traces, labels = [], []
    for i in range(120):
        y = i % 2
        traces.append(_trace(int(rng.integers(3, 12)), 0.95 if y else 0.4, seed=i))
        labels.append(y)
    v = fit(traces[:80], labels[:80], epochs=6)
    assert calibrate.auroc(v.score_batch(traces[80:]), labels[80:]) > 0.9
    assert v.calibrate(traces[80:], labels[80:], min_accuracy=0.9) is not None
    save_torch_checkpoint(v, tmp_path / "head.pt")
    assert Verifier.load(tmp_path / "head.pt").score(traces[0]) == pytest.approx(
        v.score(traces[0]), abs=1e-6)

    path = tmp_path / "traces.jsonl"
    path.write_text("\n".join(json.dumps({"features": t.tolist(), "label": y})
                              for t, y in zip(traces, labels)))
    out = tmp_path / "v.npz"
    assert main(["train", "--traces", str(path), "--out", str(out),
                 "--epochs", "3", "--ship-rate", "0.5"]) == 0
    assert main(["calibrate", "--traces", str(path), "--verifier", str(out),
                 "--min-accuracy", "0.9"]) == 0
    assert "ship_rate" in capsys.readouterr().out


def test_prescorer(tmp_path):
    pytest.importorskip("sklearn")
    from prorouter import PreScorer
    prompts = ["what colour is the sky"] * 20 + ["prove the riemann hypothesis"] * 20
    labels = [1] * 20 + [0] * 20
    ps = PreScorer.fit(prompts, labels)
    assert ps.score("what colour is the sky") > ps.score("prove the riemann hypothesis")
    ps.save(tmp_path / "p.pkl")
    again = PreScorer.load(tmp_path / "p.pkl")
    assert again.score("what colour is the sky") == pytest.approx(
        ps.score("what colour is the sky"))
    from prorouter.serving.pre_router import model_scorer
    serving = model_scorer(str(tmp_path / "p.pkl"))
    assert serving({"prompt": "what colour is the sky"}) == pytest.approx(
        ps.score("what colour is the sky"), abs=1e-6)
