"""Process-wide admission control for memory-intensive inference and explanation."""
import gc
import threading

MODEL_LOCK = threading.RLock()


def release_memory():
    gc.collect()
    # Linux's allocator can retain freed CPU tensor arenas after large requests.
    # This is an optional optimization, never required for correctness.
    try:
        import ctypes
        import sys
        if sys.platform.startswith('linux'):
            ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


class TransientPredictor:
    """A cached lightweight handle; the large SVM/backbone bundle is never cached."""

    def __init__(self, factory):
        self.factory = factory

    def predict(self, image):
        with MODEL_LOCK:
            predictor = None
            try:
                predictor = self.factory()
                return predictor.predict(image)
            finally:
                del predictor
                release_memory()
