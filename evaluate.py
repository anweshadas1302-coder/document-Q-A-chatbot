import rag

tests = [
    {"question": "your question 1", "source": "yourfile.pdf", "page": 1, "keyword": "expected word"},
    {"question": "your question 2", "source": "yourfile.pdf", "page": 3, "keyword": "expected word"},
    # add 15-20 of these from your own PDF
]

retrieval_ok = answer_ok = 0
for t in tests:
    reply, hits = rag.answer(t["question"])
    pages = {(h["source"], h["page"]) for h in hits}
    r = (t["source"], t["page"]) in pages
    a = t["keyword"].lower() in reply.lower()
    retrieval_ok += r
    answer_ok += a
    print(f"{t['question']}\n  retrieval={'PASS' if r else 'FAIL'}  answer={'PASS' if a else 'FAIL'}")

n = len(tests)
print(f"\nRetrieval accuracy: {retrieval_ok}/{n}")
print(f"Answer accuracy: {answer_ok}/{n}")