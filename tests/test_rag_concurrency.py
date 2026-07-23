import threading
from src.services.rag_search import get_rag_service, reset_rag_service, RAGSearchService


def test_get_rag_service_thread_safety(monkeypatch):
    reset_rag_service()
    constructions = []
    original_init = RAGSearchService.__init__

    def tracked_init(self, *args, **kwargs):
        constructions.append(1)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(RAGSearchService, "__init__", tracked_init)

    instances: list = [None] * 10

    def worker(idx):
        instances[idx] = get_rag_service()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(constructions) == 1
    first_instance = instances[0]
    assert first_instance is not None
    assert all(inst is first_instance for inst in instances)
