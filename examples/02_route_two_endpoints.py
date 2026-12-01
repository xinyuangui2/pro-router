"""Route a few questions between a small and a large endpoint.

    python examples/02_route_two_endpoints.py \
        http://localhost:8000/v1 Qwen/Qwen2.5-VL-7B-Instruct \
        http://localhost:8001/v1 Qwen/Qwen2.5-VL-72B-Instruct
"""
import sys

from prorouter import Endpoint, Router

small_url, small_model, large_url, large_model = sys.argv[1:5]
router = Router(small=Endpoint(small_url, small_model),
                large=Endpoint(large_url, large_model))

for question in ["What is the capital of Australia?",
                 "What is 123456789 * 987654321?",
                 "Who wrote 'The Master and Margarita'?"]:
    r = router.chat([{"role": "user", "content": question}],
                    max_tokens=128, temperature=0.0)
    print(f"[{r.tier:5s} score={r.score:.3f}] {question} -> {r.text.strip()[:80]}")

print(f"ship rate {router.ship_rate:.0%}")
