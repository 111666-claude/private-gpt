"""In-process single-flight coordination for artifact ingestion.

Concurrent ingestion requests targeting the same ``(collection, artifact)``
must not both run the delete -> parse -> embed -> write pipeline: the second
writer would delete the first writer's nodes and double the model spend.

The locks here are process-local, which covers the local scheduler and a
single Celery worker process. Distributed deployments still get correctness
from the content/processing fingerprint check — duplicate workers would each
produce an equivalent, idempotent result — but only one in-process request
performs the actual write.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class IngestionLockManager:
    """Holds one reentrant-free lock per (collection, artifact) key."""

    def __init__(self) -> None:
        self._locks: dict[tuple[str, str], threading.RLock] = {}
        self._registry_lock = threading.Lock()

    def _lock_for(self, collection: str, artifact: str) -> threading.RLock:
        key = (collection, artifact)
        with self._registry_lock:
            lock = self._locks.get(key)
            if lock is None:
                # Reentrant: populate() holds the lock across the whole
                # pipeline while load_index() re-enters it for the write.
                lock = threading.RLock()
                self._locks[key] = lock
            return lock

    @contextmanager
    def lock(self, collection: str, artifact: str) -> Iterator[None]:
        """Serialize ingestion writes for one artifact.

        A second concurrent request for the same key blocks here; once it
        enters the critical section the fingerprint check lets it observe
        the first request's committed result and skip every expensive step.
        """
        lock = self._lock_for(collection, artifact)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
