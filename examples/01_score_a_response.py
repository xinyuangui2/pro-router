"""Score one answer from an OpenAI-compatible server.

    python examples/01_score_a_response.py http://localhost:8000/v1 Qwen/Qwen2.5-VL-7B-Instruct
"""
import sys

from prorouter import Endpoint, Verifier

base_url, model = sys.argv[1], sys.argv[2]
ask = Endpoint(base_url, model)
verifier = Verifier.from_pretrained()

response = ask([{"role": "user", "content": "What is the 20th prime number?"}],
               logprobs=True, top_logprobs=20, max_tokens=64, temperature=0.0)

score = verifier.score(response)
print(response["choices"][0]["message"]["content"])
print(f"verifier score {score:.3f}; threshold {verifier.threshold:.3f}; "
      f"{'ship' if score >= verifier.threshold else 'escalate'}")
