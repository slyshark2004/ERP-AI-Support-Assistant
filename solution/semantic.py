"""Local MiniLM inference and document embedding cache."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

class Encoder:
    def __init__(self, docs):
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        self.model = ort.InferenceSession("models/model.onnx", settings, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file("models/tokenizer.json")
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        texts = [doc["text"] for doc in docs]
        digest = sha256(json.dumps(texts).encode()).hexdigest()
        cache = Path("index") / f"minilm-v1-{digest}.npy"
        if not cache.exists():
            batches = [self.encode(texts[i:i+16]) for i in range(0, len(texts), 16)]
            np.save(cache, np.vstack(batches))
        self.matrix = np.load(cache, allow_pickle=False)

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        ids = np.array([x.ids for x in batch], dtype=np.int64)
        mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
        inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        hidden = self.model.run(None, inputs)[0]
        weights = mask[:, :, None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1).clip(min=1)
        lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / lengths.clip(min=1e-12)

    def similarities(self, text):
        vector = self.encode([text])[0]
        return self.matrix @ vector
